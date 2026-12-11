#include <string.h>
#include "FFTEngine.h"
#include "SimpleRingBuffer.h"
#include "NeuralNetModelConstructor.h"
#include "NeuralNetLayerResidualConnection.h"
#include "NeuralNetLayerFunction.h"
#include "NoiseSuppressorModules.h"
#include "LOG_Function.h"

#define EPSILON				(1e-7f)
#define LN2_F 				(0.6931471805599453f)
#define SCI_FLOOR			(1e-2f)
#define LOG_FLOOR			(2e-3f)

//=====================================================================================
// スペクトル損失測定用構造体
//=====================================================================================
typedef struct tagSpectralLossMonitor {
	flt32_t		lossTotal;		//Total Loss
	flt32_t		lossMse;		//Mean Square Error Loss
	flt32_t		lossSc;			//Spectral Convergence Loss
	flt32_t		lossLmstft;		//Log Magnitude STFT Loss
} SpectralLossMonitor;

//==========================================================================
// memcpy
//==========================================================================
static
void
self_memcpy(void* pd, void* ps, uint32_t size) {
	unsigned char* d = (unsigned char*)pd;
	unsigned char* s = (unsigned char*)ps;
	while (size > 0) {
		*d++ = *s++;
		size--;
	}
}

//==========================================================================
// zero memory set
//==========================================================================
static
void
zero_memset(void* pd, uint32_t size) {
	unsigned char* d = (unsigned char*)pd;
	while (size > 0) {
		*d++ = 0;
		size--;
	}
}

//==========================================================================
//logf近似計算
//==========================================================================
static
flt32_t
fast_logf(flt32_t x) {
	//-----------------------------------------------------
	//エラーハンドリング
	//-----------------------------------------------------
	if (x <= EPSILON) {
		x = EPSILON;
	}
	//-----------------------------------------------------
	// ビット抽出による指数部 (e) と仮数部 (m) の分解
	//-----------------------------------------------------
	uint32_t ix;
	self_memcpy(&ix, &x, sizeof(flt32_t));
	int32_t e = (int32_t)((ix >> 23) & 0xFF) - 127;
	ix = (ix & 0x007FFFFF) | 0x3F800000; // 仮数部を [1.0, 2.0] にスケーリング
	flt32_t m;
	self_memcpy(&m, &ix, sizeof(flt32_t));
	//-----------------------------------------------------
	// 範囲を [1/sqrt(2), sqrt(2)] 付近に調整
	//-----------------------------------------------------
	if (m > 1.41421356237f) {
		m *= 0.5f;
		e += 1;
	}
	//-----------------------------------------------------
	// f = m - 1.0 における ln(1 + f) の Remez 5次多項式近似
	//-----------------------------------------------------
	flt32_t f = m - 1.0f;
	//-----------------------------------------------------
	// ホーナー法による多項式評価: f * (p0 + f * (p1 + f * (p2 + f * (p3 + f * p4))))
	// minimax 係数
	//-----------------------------------------------------
	flt32_t p0 = 0.99999994f;
	flt32_t p1 = -0.49999653f;
	flt32_t p2 = 0.33329022f;
	flt32_t p3 = -0.24867162f;
	flt32_t p4 = 0.19448152f;
	flt32_t poly = f * (p0 + f * (p1 + f * (p2 + f * (p3 + f * p4))));
	//-----------------------------------------------------
	// ln(x) = poly + e * ln(2)
	//-----------------------------------------------------
	return poly + ((flt32_t)e * LN2_F);
}

//=====================================================================================
// wave file reading and creation
//=====================================================================================
typedef struct {
	uint16_t audio_format;   // 1 = リニアPCM
	uint16_t num_channels;   // 1 = モノラル, 2 = ステレオ
	uint32_t sample_rate;    // サンプリング周波数 (例: 44100)
	uint32_t byte_rate;      // 1秒あたりのバイト数
	uint16_t block_align;    // 1サンプルあたりのバイト数
	uint16_t bits_per_sample;// 量子化ビット数 (例: 16)
} WavFmt;

static
bool_t
read_wav_16bit(const char* filename, WavFmt* fmt, int16_t** samples, size_t* num_samples) {
	FILE* fp = fopen(filename, "rb");
	if (!fp) {
		perror("file open error!");
		return FALSE;
	}
	// RIFFヘッダー (12バイト)
	char riff_id[4];
	uint32_t riff_size;
	char wave_id[4];
	if (fread(riff_id, 1, 4, fp) != 4 ||
		fread(&riff_size, 4, 1, fp) != 1 ||
		fread(wave_id, 1, 4, fp) != 4) {
		fclose(fp);
		return FALSE;
	}
	if (memcmp(riff_id, "RIFF", 4) != 0 || memcmp(wave_id, "WAVE", 4) != 0) {
		fprintf(stderr, "file not WAV format\n");
		fclose(fp);
		return FALSE;
	}
	bool_t fmt_found = FALSE;
	bool_t data_found = FALSE;
	uint32_t data_size = 0;
	// 各チャンクを走査
	while (!data_found) {
		char chunk_id[4];
		uint32_t chunk_size = 0;
		if (fread(chunk_id, 1, 4, fp) != 4 || fread(&chunk_size, 4, 1, fp) != 1) {
			break;
		}
		if (memcmp(chunk_id, "fmt ", 4) == 0) {
			if (chunk_size < 16) {
				fprintf(stderr, "invalid fmt chunk\n");
				fclose(fp);
				return FALSE;
			}
			if (fread(&fmt->audio_format, 2, 1, fp) != 1 ||
				fread(&fmt->num_channels, 2, 1, fp) != 1 ||
				fread(&fmt->sample_rate, 4, 1, fp) != 1 ||
				fread(&fmt->byte_rate, 4, 1, fp) != 1 ||
				fread(&fmt->block_align, 2, 1, fp) != 1 ||
				fread(&fmt->bits_per_sample, 2, 1, fp) != 1) {
				fclose(fp);
				return FALSE;
			}
			// 拡張領域があればスキップ
			if (chunk_size > 16) {
				fseek(fp, (long)(chunk_size - 16), SEEK_CUR);
			}
			fmt_found = TRUE;
		}
		else if (memcmp(chunk_id, "data", 4) == 0) {
			if (!fmt_found) {
				fprintf(stderr, "bad format, data exist before fmt chunk\n");
				fclose(fp);
				return FALSE;
			}
			data_size = chunk_size;
			*num_samples = data_size / sizeof(int16_t);
			*samples = (int16_t*)malloc(data_size);
			if (!*samples) {
				perror("memory allocation failed");
				fclose(fp);
				return FALSE;
			}
			if (fread(*samples, 1, data_size, fp) != data_size) {
				free(*samples);
				*samples = NULL;
				fclose(fp);
				return FALSE;
			}
			data_found = TRUE;
		}
		else {
			// LISTやfactなどの未知チャンクはスキップ
			fseek(fp, (long)chunk_size, SEEK_CUR);
		}
	}
	fclose(fp);
	if (!fmt_found || !data_found) {
		fprintf(stderr, "neccesary chunk not found\n");
		free(*samples);
		*samples = NULL;
		return FALSE;
	}
	if (fmt->audio_format != 1 || fmt->bits_per_sample != 16) {
		fprintf(stderr, "bat audio format, only 16bit linear PCM allowed. (format=%u, bits=%u)\n", fmt->audio_format, fmt->bits_per_sample);
		free(*samples);
		*samples = NULL;
		return FALSE;
	}
	return TRUE;
}

static
bool_t
write_wav_16bit(const char* filename, uint32_t sample_rate, uint16_t num_channels, const int16_t* samples, size_t num_samples) {
	FILE* fp = fopen(filename, "wb"); // 新規作成（既存時は上書き）
	if (!fp) {
		perror("file creation failed");
		return FALSE;
	}
	uint16_t bits_per_sample = 16;
	uint16_t block_align = num_channels * (bits_per_sample / 8);
	uint32_t byte_rate = sample_rate * block_align;
	uint32_t data_size = (uint32_t)(num_samples * sizeof(int16_t));
	uint32_t riff_size = 36 + data_size;
	uint32_t fmt_size = 16;
	uint16_t audio_format = 1; // 1 = リニアPCM
	// RIFFヘッダー
	fwrite("RIFF", 1, 4, fp);
	fwrite(&riff_size, 4, 1, fp);
	fwrite("WAVE", 1, 4, fp);
	// fmtチャンク
	fwrite("fmt ", 1, 4, fp);
	fwrite(&fmt_size, 4, 1, fp);
	fwrite(&audio_format, 2, 1, fp);
	fwrite(&num_channels, 2, 1, fp);
	fwrite(&sample_rate, 4, 1, fp);
	fwrite(&byte_rate, 4, 1, fp);
	fwrite(&block_align, 2, 1, fp);
	fwrite(&bits_per_sample, 2, 1, fp);
	// dataチャンク
	fwrite("data", 1, 4, fp);
	fwrite(&data_size, 4, 1, fp);
	fwrite(samples, sizeof(int16_t), num_samples, fp);
	fclose(fp);
	return TRUE;
}

//=====================================================================================
// ファイル名リストから個々のファイル名を取得する
//=====================================================================================
static
void
getList(char* pFileListText, char** ppFiles, uint32_t* pNumberOfFiles, uint32_t maxFiles) {
	char* pLast;
	char* pFileNameHead = pFileListText;
	char* pTextHead;
	int	length = 0;
	while (*pFileNameHead != '\0') {
		length++;
		pFileNameHead++;
	}
	pLast = pFileListText + length;
	pFileNameHead = pFileListText;
	pTextHead = pFileNameHead;
	*pNumberOfFiles = 0;
	while (pTextHead <= pLast) {
		if (*pTextHead == '\n' || *pTextHead == '\0') {
			*pTextHead = '\0';
			if (pFileNameHead != pTextHead) {
				ppFiles[*pNumberOfFiles] = pFileNameHead;
				(*pNumberOfFiles)++;
				if (*pNumberOfFiles == maxFiles) {
					return;
				}
			}
			pFileNameHead = pTextHead + 1;
			pTextHead = pFileNameHead;
		}
		else {
			pTextHead++;
		}
	}
}

//=====================================================================================
// 音声データから指定されたフレーム数のスペクトル系列を作成する
//=====================================================================================
static
uint32_t
computeComplexSpectrum(
	uint32_t	soundFrameLength,				//処理フレーム長（FFTするサイズ）
	uint32_t	soundFrameShift,				//フレームシフト値
	uint32_t	nInputFrames,					//入力に利用するフレーム数
	uint32_t	nOutputFrames,					//出力に利用するフレーム数
	uint32_t	lowFreqCuttingIndex,			//低周波カットするスペクトルのインデックス値
	int16_t*	pSoundData,						//音声データバッファ
	uint32_t	soundDataSize,					//音声データサンプル
	flt32_t		complexSpectrumScalingFactor,	//FFT後のスペクトルに乗算する係数
	flt32_t**	ppComplexSpectrumSequenceArray,	//入力に利用する複素スペクトル配列
	flt32_t**	ppCleanComplexSpectrumArray)	//出力に利用する複素スペクトル配列
{
	//-------------------------------------------
	// チェック
	//-------------------------------------------
	if(soundDataSize < soundFrameLength){
		return 0;
	}
	//-------------------------------------------
	// スペクトル次元
	//-------------------------------------------
	uint32_t spectrumDim = soundFrameLength / 2;
	uint32_t nSpectrumFrames = (soundDataSize - soundFrameLength) / soundFrameShift;
	//-------------------------------------------
	// FFTエンジン
	//-------------------------------------------
	uint32_t	workAreaSizeIn32BitWord = FFTEngine_getSizeIn32BitWord(soundFrameLength, FFT_WINDOW_FUNCTION_TYPE_HANNING);
	uint32_t* pFFTEngineWorkArea = (uint32_t*)malloc(sizeof(uint32_t) * workAreaSizeIn32BitWord);
	if (pFFTEngineWorkArea == NULL) {
		return 0;
	}
	FFTEngineHandle hFFTEngine = FFTEngine_construct(soundFrameLength, FFT_WINDOW_FUNCTION_TYPE_HANNING, pFFTEngineWorkArea, workAreaSizeIn32BitWord);
	//-------------------------------------------
	// バッファー
	//-------------------------------------------
	flt32_t* pRealPartSignal = (flt32_t*)malloc(sizeof(flt32_t) * soundFrameLength);
	flt32_t* pImagPartSignal = (flt32_t*)malloc(sizeof(flt32_t) * soundFrameLength);
	flt32_t* pComplexSpectrum = (flt32_t*)malloc(sizeof(flt32_t) * 2 * spectrumDim);
	if (pRealPartSignal == NULL || pImagPartSignal == NULL || pComplexSpectrum == NULL) {
		return 0;
	}
	//-------------------------------------------
	// スペクトルリングバッファー
	//-------------------------------------------
	SimpleRingBuffer complexSpectrumRingBuffer;
	int32_t unitDataSizeIn32BitWord = (2 * spectrumDim * sizeof(float)) / sizeof(uint32_t);
	int32_t nTotalUnit = 100;
	flt32_t* pComplexSpectrumBuffer = (flt32_t*)malloc(sizeof(flt32_t) * 2 * spectrumDim * nTotalUnit);
	if (pComplexSpectrumBuffer == NULL) {
		return 0;
	}
	SimpleRingBuffer_construct(&complexSpectrumRingBuffer, (uint32_t*)pComplexSpectrumBuffer, unitDataSizeIn32BitWord, nTotalUnit);
	SimpleRingBuffer_clear(&complexSpectrumRingBuffer);
	//
	uint32_t spectrumCounter = 0;
	for (uint32_t j = 0; j < nSpectrumFrames; j++) {
		int16_t* pSoundHead = pSoundData + j * soundFrameShift;
		//------------------------------------------------------------------------
		// 
		//　複素スペクトル生成
		// 
		//------------------------------------------------------------------------
		for (uint32_t k = 0; k < soundFrameLength; k++) {
			pRealPartSignal[k] = (flt32_t)pSoundHead[k];
			pImagPartSignal[k] = 0.0f;
		}
		FFTEngine_perform(hFFTEngine, pRealPartSignal, pImagPartSignal, soundFrameLength, FFT_TYPE_REGULAR, TRUE); // window利用
		//------------------------------------------------------------------------
		//低次元は0とする
		//------------------------------------------------------------------------
		for (uint32_t k = 0; k < lowFreqCuttingIndex; k++) {
			pComplexSpectrum[2 * k] = 0.0f;
			pComplexSpectrum[2 * k + 1] = 0.0f;
		}
		for (uint32_t k = lowFreqCuttingIndex; k < spectrumDim; k++) {
			pComplexSpectrum[2 * k] = pRealPartSignal[k];
			pComplexSpectrum[2 * k + 1] = pImagPartSignal[k];
		}
		//------------------------------------------------------------------------
		//　スケーリング
		//------------------------------------------------------------------------
		for (uint32_t k = 0; k < 2 * spectrumDim; k++) {
			pComplexSpectrum[k] /= (flt32_t)spectrumDim;
			pComplexSpectrum[k] *= complexSpectrumScalingFactor;
		}
		//------------------------------------------------------------------------
		//　Ring bufferに書き込み
		//------------------------------------------------------------------------
		SimpleRingBuffer_singleWrite(&complexSpectrumRingBuffer, (uint32_t*)pComplexSpectrum);
		//------------------------------------------------------------------------
		//　リングバッファーから入力データシーケンスを読み取る
		//------------------------------------------------------------------------
		if (j < nInputFrames) {
			SimpleRingBuffer_moveReadPointer(&complexSpectrumRingBuffer, 1);
		}
		else {
			//------------------------------------------------------------------------
			//　複素スペクトル
			//------------------------------------------------------------------------
			flt32_t* pSpectrumSequence = ppComplexSpectrumSequenceArray[spectrumCounter];
			flt32_t* pFrameSpectrum[9];
			for (int32_t k = 0; k < (int)nInputFrames; k++) {
				pFrameSpectrum[k] = (flt32_t*)SimpleRingBuffer_getObjectRelative(&complexSpectrumRingBuffer, -k);
			}
			for (int32_t k = 0; k < (int)nInputFrames; k++) {
				int index = (int)nInputFrames - k - 1;
				self_memcpy(pSpectrumSequence, pFrameSpectrum[index], 2 * spectrumDim * sizeof(flt32_t));
				pSpectrumSequence += (2 * spectrumDim);
			}
			SimpleRingBuffer_moveReadPointer(&complexSpectrumRingBuffer, 1);
			if (ppCleanComplexSpectrumArray != NULL) {
				pSpectrumSequence = ppCleanComplexSpectrumArray[spectrumCounter];
				for (int32_t k = 0; k < (int)nOutputFrames; k++) {
					int index = (int)nOutputFrames - k - 1;
					self_memcpy(pSpectrumSequence, pFrameSpectrum[index], 2 * spectrumDim * sizeof(flt32_t));
					pSpectrumSequence += (2 * spectrumDim);
				}
			}
			spectrumCounter++;
		}
	}
	//-------------------------------------------------
	//	メモリ解放
	//-------------------------------------------------
	free(pFFTEngineWorkArea);
	free(pRealPartSignal);
	free(pImagPartSignal);
	free(pComplexSpectrum);
	free(pComplexSpectrumBuffer);
	return spectrumCounter;
}

//==========================================================================
// Mean Square Error + Spectral Convergence + Log Magnitude STFT
//==========================================================================
static
void
complexSpectralLoss(
	uint32_t				arraySize,						//複素スペクトル配列数（実部と虚部両方を含む）
	flt32_t					lammda_csmsel,					//MSE損失係数
	flt32_t					lammda_scl,						//SC損失係数
	flt32_t					lammda_lmstftl,					//LMSTFT損失係数
	flt32_t*				pTargetComplexSpectrumArray,	//教師複素スペクトル
	flt32_t*				pPredictedComplexSpectrumArray,	//予測複素スペクトル
	flt32_t*				pAmplitudeSpectrumArray,		//一時計算用に利用される振幅スペクトルを保持するバッファ　次元:arraySize
	SpectralLossMonitor*	pLossMonitor,					//スペクトル損失測定用構造体
	flt32_t*				pDLossArray						//損失微分値（出力）
) {					
	uint32_t i;
	uint32_t spectrumDim = arraySize / 2;
	//---------------------------------------------
	// 振幅スペクトラムの生成
	// pAmplitudeSpectrumArrayの前半部にtargetの振幅、後半部にpredictedの振幅とする
	//---------------------------------------------
	flt32_t* pTarget = pTargetComplexSpectrumArray;
	flt32_t* pPredicted = pPredictedComplexSpectrumArray;
	flt32_t* pAmp_t = pAmplitudeSpectrumArray;
	flt32_t* pAmp_p = pAmplitudeSpectrumArray + spectrumDim;
	for (i = 0; i < spectrumDim; i++) {
		flt32_t t_r = *pTarget++;
		flt32_t t_i = *pTarget++;
		flt32_t p_r = *pPredicted++;
		flt32_t p_i = *pPredicted++;
		*pAmp_t++ = low_cost_sqrt(t_r * t_r + t_i * t_i,4);
		*pAmp_p++ = low_cost_sqrt(p_r * p_r + p_i * p_i,4);
	}
	//---------------------------------------------
	// complex spectrum mean square error
	//---------------------------------------------
	pTarget = pTargetComplexSpectrumArray;
	pPredicted = pPredictedComplexSpectrumArray;
	flt32_t comlex_mse_sum = 0.0f;
	for (i = 0; i < arraySize; i++) {
		flt32_t mse = *pPredicted++ - *pTarget++;
		comlex_mse_sum += mse * mse;
	}
	flt32_t comlex_msel = comlex_mse_sum / (flt32_t)arraySize;
	//---------------------------------------------
	// Spectral Convergence Loss
	//---------------------------------------------
	pAmp_t = pAmplitudeSpectrumArray;
	pAmp_p = pAmplitudeSpectrumArray + spectrumDim;
	flt32_t scl_diff_sum = 0.0f;
	flt32_t scl_target_sum = 0.0f;
	for (i = 0; i < spectrumDim; i++) {
		flt32_t amp_t = *pAmp_t++;
		flt32_t amp_p = *pAmp_p++;
		//振幅差分の二乗
		flt32_t diff = amp_t - amp_p;
		scl_diff_sum += diff * diff;
		//ターゲットの二乗
		scl_target_sum += amp_t * amp_t;
	}
	flt32_t scl_diff_norm = low_cost_sqrt(scl_diff_sum,4);
	flt32_t scl_target_norm = low_cost_sqrt(scl_target_sum,4);
	flt32_t scl_numerator = scl_diff_norm;
	flt32_t scl_denominator = scl_target_norm;
	flt32_t scl = scl_numerator / (scl_denominator + SCI_FLOOR);
	//---------------------------------------------
	// Log Magnitude STFT Loss
	//---------------------------------------------
	pAmp_t = pAmplitudeSpectrumArray;
	pAmp_p = pAmplitudeSpectrumArray + spectrumDim;
	flt32_t lmstftl_norm = 0.0f;
	for (i = 0; i < spectrumDim; i++) {
		flt32_t amp_t = *pAmp_t++;
		flt32_t amp_p = *pAmp_p++;
		flt32_t diff_log = fast_logf(amp_t + LOG_FLOOR) - fast_logf(amp_p + LOG_FLOOR);
		lmstftl_norm += diff_log * diff_log;
	}
	flt32_t lmstftl = lmstftl_norm / (flt32_t)spectrumDim;
	//---------------------------------------------
	// losses
	//---------------------------------------------
	if (pLossMonitor != NULL) {
		flt32_t total_loss = lammda_csmsel * comlex_msel + lammda_scl * scl + lammda_lmstftl * lmstftl;
		pLossMonitor->lossTotal		= total_loss;
		pLossMonitor->lossMse		= lammda_csmsel * comlex_msel;
		pLossMonitor->lossSc		= lammda_scl * scl;
		pLossMonitor->lossLmstft	= lammda_lmstftl * lmstftl;
	}
	//---------------------------------------------
	// total loss微分値
	//---------------------------------------------
	if (pDLossArray != NULL) {
		pTarget = pTargetComplexSpectrumArray;
		pPredicted = pPredictedComplexSpectrumArray;
		pAmp_t = pAmplitudeSpectrumArray;
		pAmp_p = pAmplitudeSpectrumArray + spectrumDim;
		flt32_t* pDLoss = pDLossArray;
		for (i = 0; i < spectrumDim; i++) {
			flt32_t complex_r_t = *pTarget++;
			flt32_t complex_i_t = *pTarget++;
			flt32_t complex_r_p = *pPredicted++;
			flt32_t complex_i_p = *pPredicted++;
			flt32_t amp_t = *pAmp_t++;
			flt32_t amp_p = *pAmp_p++;
			//---------------------------------------------
			// complex spectrum mean square error微分値
			//---------------------------------------------
			flt32_t diff_complex_r = (complex_r_p - complex_r_t);
			flt32_t diff_complex_i = (complex_i_p - complex_i_t);
			flt32_t dcsmse_r = 2.0f * diff_complex_r / (flt32_t)arraySize;
			flt32_t dcsmse_i = 2.0f * diff_complex_i / (flt32_t)arraySize;
			//---------------------------------------------
			// sclの微分
			//---------------------------------------------
			flt32_t dscl = (amp_p - amp_t) / (scl_numerator * (scl_denominator + SCI_FLOOR));
			//---------------------------------------------
			// lmstflの微分
			//---------------------------------------------
			flt32_t diff_log = fast_logf(amp_t + LOG_FLOOR) - fast_logf(amp_p + LOG_FLOOR);
			flt32_t dlmstfl = -2.0f * diff_log / ((amp_p + LOG_FLOOR) * (flt32_t)spectrumDim);
			//---------------------------------------------
			// scl,lmstflそれぞれのamplitude生成に関する微分
			//---------------------------------------------
			amp_p = amp_p + EPSILON;
			// scl(r,i)
			flt32_t dscl_r = dscl * complex_r_p / amp_p;
			flt32_t dscl_i = dscl * complex_i_p / amp_p;
			// lmstfl(r,i)
			flt32_t dlmstfl_r = dlmstfl * complex_r_p / amp_p;
			flt32_t dlmstfl_i = dlmstfl * complex_i_p / amp_p;
			//---------------------------------------------
			// 損失の最終微分値
			//---------------------------------------------
			*pDLoss++ = lammda_csmsel * dcsmse_r + lammda_scl * dscl_r + lammda_lmstftl * dlmstfl_r;
			*pDLoss++ = lammda_csmsel * dcsmse_i + lammda_scl * dscl_i + lammda_lmstftl * dlmstfl_i;
		}
	}
}

/* https://ja.wikipedia.org/wiki/Xorshift */
/* The state word must be initialized to non-zero */
static
uint32_t
xorshift32(uint32_t* pa)
{
	/* Algorithm "xor" from p. 4 of Marsaglia, "Xorshift RNGs" */
	uint32_t x = *pa;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	return *pa = x;
}

//=====================================================================================
// 指定されたリストにある音声ファイルを読み込み、単フレームの複素スペクトル学習データを作成する
// ノイズ重畳波形のスペクトル＋オリジナル波形のスペクトルを組とする学習データ
//=====================================================================================
bool_t
createTrainingFile(
	char*		pTrainingFileName,				//生成されるトレーニングファイル名
	char*		pTrainSoundFileList,			//トレーニング音声ファイルリスト
	char*		pNoiseSoundFileName,			//重畳ノイズファイル名
	bool_t		fShuffling,						//1音声データにおいてデータをシャッフルする
	uint32_t	maxTrainingSoundFiles,			//最大学習音声データファイル数
	uint32_t	soundFrameLength,				//処理フレーム長（FFTするサイズ）
	uint32_t	nInputFrames,					//入力フレーム数
	uint32_t	nOutputFrames,					//出力フレーム数
	uint32_t	nVoiceScalingFactors,			//学習音声に乗算するスケーリング数（下の値の配列数）
	flt32_t*	pVoiceScalingFactors,			//学習音声に乗算するスケーリング値配列
	flt32_t		noiseFactor,					//ノイズ係数
	uint32_t	lowFreqCuttingIndex,			//低周波カットするスペクトルのインデックス値
	flt32_t		complexSpectrumScalingFactor)	//FFT後のスペクトルに乗算する係数
{
	uint32_t spectrumDim = soundFrameLength / 2;
	uint32_t soundFrameShift = soundFrameLength / 2;
	//-------------------------------------------------
	//	トレーニング音声ファイルリストファイルオープン
	//-------------------------------------------------
	FILE* fp = fopen(pTrainSoundFileList, "rb");
	if (fp == NULL) {
		printf("file open error : % s\n", pTrainSoundFileList);
		return FALSE;
	}
	//-------------------------------------------------
	//	データサイズ取得
	//-------------------------------------------------
	fseek(fp, 0, SEEK_END);
	uint32_t fileSizeInByte = ftell(fp);
	//-------------------------------------------------
	//	ファイルリスト読み込み
	//-------------------------------------------------
	fseek(fp, 0, SEEK_SET);
	char* pFileList = (char*)malloc(sizeof(char) * (fileSizeInByte + 1));
	if (pFileList ==NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	fread(pFileList, sizeof(char), fileSizeInByte, fp);
	pFileList[fileSizeInByte] = '\0';
	//-------------------------------------------------
	//	ファイルクローズ
	//-------------------------------------------------
	fclose(fp);
	//-------------------------------------------------
	//	ファイル名収集
	//------------------------------------------------
	char** ppfileNames = (char**)malloc(sizeof(char*) * maxTrainingSoundFiles);
	if (ppfileNames==NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	uint32_t numberOfFiles = 0;
	getList(pFileList, ppfileNames, &numberOfFiles, maxTrainingSoundFiles);
	if (numberOfFiles == 0) {
		printf("error, no sound file read\n");
		return FALSE;
	}
	//-------------------------------------------------
	//	ノイズサウンド読み込み
	//------------------------------------------------
	WavFmt fmt = { 0 };
	int16_t* pNoiseSoundData = NULL;
	size_t num_noise_samples = 0;
	bool_t fStatus = read_wav_16bit(pNoiseSoundFileName, &fmt, &pNoiseSoundData, &num_noise_samples);
	if (fStatus == FALSE) {
		//error
		printf("file open error : % s\n", pNoiseSoundFileName);
		return FALSE;
	}
	//-------------------------------------------------
	//	トレーニングファイル生成
	//-------------------------------------------------
	FILE* fpTrain = fopen(pTrainingFileName, "wb");
	if (fpTrain == NULL) {
		printf("file open error : % s\n", pTrainingFileName);
		return FALSE;
	}
	//-------------------------------------------------
	//	指定された音声に対し、学習データを作成する
	//------------------------------------------------
	uint32_t noiseIndex = 0;
	for (uint32_t i = 0; i < numberOfFiles; i++) {
		printf("%s\n", ppfileNames[i]);
		//-------------------------------------------------
		//	音声データ読み込み
		//------------------------------------------------
		int16_t* pSoundData = NULL;
		size_t num_samples = 0;
		fStatus = read_wav_16bit(ppfileNames[i], &fmt, &pSoundData, &num_samples);
		if (fStatus == FALSE) {
			//error
			printf("file open error : % s\n", ppfileNames[i]);
			return FALSE;
		}
		//-------------------------------------------
		// スケーリングされた音声データバッファ
		//-------------------------------------------
		int16_t* pScaledSoundData = (int16_t*)malloc(sizeof(int16_t) * num_samples);
		if (pScaledSoundData == NULL) {
			printf("memory allocation failed\n");
			return FALSE;
		}
		//-------------------------------------------
		// ノイズ重畳音声データバッファ
		//-------------------------------------------
		int16_t* pNoiseSuperposedSoundData = (int16_t*)malloc(sizeof(int16_t) * num_samples);
		if (pNoiseSuperposedSoundData == NULL) {
			printf("memory allocation failed\n");
			return FALSE;
		}
		//-------------------------------------------------
		//	フレーム数
		//-------------------------------------------------
		uint32_t nMaxFrames = num_samples / soundFrameShift;
		//-------------------------------------------------
		//	複素スペクトルバッファの確保
		//-------------------------------------------------
		flt32_t** ppComplexSpectrumArray = (flt32_t**)malloc(sizeof(flt32_t*) * nMaxFrames);
		if (ppComplexSpectrumArray == NULL) {
			printf("memory allocation failed\n");
			return FALSE;
		}
		for (uint32_t j = 0; j < nMaxFrames; j++) {
			ppComplexSpectrumArray[j] = (flt32_t*)malloc(sizeof(flt32_t) * nInputFrames * spectrumDim * 2);
			if (ppComplexSpectrumArray[j] == NULL) {
				printf("memory allocation failed\n");
				return FALSE;
			}
		}
		//クリーンスペクトル
		flt32_t** ppCleanComplexSpectrumArray = (flt32_t**)malloc(sizeof(flt32_t*) * nMaxFrames);
		if (ppCleanComplexSpectrumArray == NULL) {
			printf("memory allocation failed\n");
			return FALSE;
		}
		for (uint32_t j = 0; j < nMaxFrames; j++) {
			ppCleanComplexSpectrumArray[j] = (flt32_t*)malloc(sizeof(flt32_t) * nOutputFrames * spectrumDim * 2);
			if (ppCleanComplexSpectrumArray[j] == NULL) {
				printf("memory allocation failed\n");
				return FALSE;
			}
		}
		//------------------------------------------------------------------------
		//　複素スペクトルバッファ確保
		//------------------------------------------------------------------------
		flt32_t* pComplexSpectrum = (flt32_t*)malloc(sizeof(flt32_t) * spectrumDim * 2);
		if (pComplexSpectrum == NULL) {
			printf("memory allocation failed\n");
			return FALSE;
		}
		//------------------------------------------------------------------------
		//	音声データをスケーリングしてノイズ重畳を行い、その複素スペクトル系列を得る
		//------------------------------------------------------------------------
		for (uint32_t iScaling = 0; iScaling < nVoiceScalingFactors; iScaling++) {
			flt32_t scalingFactor = pVoiceScalingFactors[iScaling];
			//------------------------------------------------------------------------
			//	音声データにノイズを重畳する
			//------------------------------------------------------------------------
			for (uint32_t k = 0; k < num_samples; k++) {
				flt32_t Voice = scalingFactor * (flt32_t)pSoundData[k];
				if (Voice < -32767) {
					Voice = -32767;
				}
				if (Voice > 32767) {
					Voice = 32767;
				}
				pScaledSoundData[k] = (int16_t)Voice;
			}
			//------------------------------------------------------------------------
			//	音声データにノイズを重畳する
			//------------------------------------------------------------------------
			for (uint32_t k = 0; k < num_samples; k++) {
				noiseIndex = noiseIndex % num_noise_samples;
				flt32_t Noise = noiseFactor * (flt32_t)pNoiseSoundData[noiseIndex];
				flt32_t Voice = (flt32_t)pScaledSoundData[k] + Noise;
				if (Voice < -32767) {
					Voice = -32767;
				}
				if (Voice > 32767) {
					Voice = 32767;
				}
				pNoiseSuperposedSoundData[k] = (int16_t)Voice;
				noiseIndex++;
			}
			//------------------------------------------------------------------------
			//　clean spectrum
			//------------------------------------------------------------------------
			uint32_t spectrumCounter = computeComplexSpectrum(
				soundFrameLength,
				soundFrameShift,
				nInputFrames,
				nOutputFrames,
				lowFreqCuttingIndex,
				pScaledSoundData,			// scaled original sound
				num_samples,
				complexSpectrumScalingFactor,
				ppComplexSpectrumArray,
				ppCleanComplexSpectrumArray);
			if (spectrumCounter == 0) {
				printf("error when obtaining complex spectrum\n");
			}
			//------------------------------------------------------------------------
			//　noisy spectrum
			//------------------------------------------------------------------------
			spectrumCounter = computeComplexSpectrum(
				soundFrameLength,
				soundFrameShift,
				nInputFrames,
				nOutputFrames,
				lowFreqCuttingIndex,
				pNoiseSuperposedSoundData,	// noisy sound
				num_samples,
				complexSpectrumScalingFactor,
				ppComplexSpectrumArray,
				NULL);
			if (spectrumCounter == 0) {
				printf("error when obtaining complex spectrum\n");
			}
			//------------------------------------------------------------------------
			//　学習データ書き込み　学習スペクトル＋教師スペクトル（クリーンスペクトル）
			//　乱数によりシャッフルする
			//------------------------------------------------------------------------
			bool_t* pCopied = (bool_t*)malloc(sizeof(bool_t)*spectrumCounter);
			for (uint32_t k = 0; k < spectrumCounter; k++) {
				pCopied[k] = FALSE;
			}
			uint32_t a = 12345;
			uint32_t size = spectrumCounter;
			uint32_t index = 0;
			while (size > 0) {
				if (fShuffling == TRUE) {
					//シャッフルする場合は乱数でコピーするインデックスを決める
					index = xorshift32(&a);
					index %= spectrumCounter;
					//すでにコピー済みかを調べる
					if (pCopied[index] == TRUE) {
						//すでにコピー済み
						continue;
					}
				}
				//noisy sound spectrum for input
				fwrite(ppComplexSpectrumArray[index], sizeof(flt32_t), nInputFrames * spectrumDim * 2, fpTrain);
				//clean sound spectrum for teacher
				fwrite(ppCleanComplexSpectrumArray[index], sizeof(flt32_t), nOutputFrames * spectrumDim * 2, fpTrain);
				//このデータはコピーした
				pCopied[index] = TRUE;
				//カウントダウン
				size--;	
				//次のインデックスへ、シャッフルしない場合にのみ利用
				index++;
			}
			free(pCopied);
		}
		//メモリ解放
		free(pSoundData);
		free(pScaledSoundData);
		free(pNoiseSuperposedSoundData);
		for (uint32_t j = 0; j < nMaxFrames; j++) {
			free(ppComplexSpectrumArray[j]);
		}
		for (uint32_t j = 0; j < nMaxFrames; j++) {
			free(ppCleanComplexSpectrumArray[j]);
		}
		free(ppComplexSpectrumArray);
		free(ppCleanComplexSpectrumArray);
		free(pComplexSpectrum);
	}
	//-------------------------------------------------
	//	ファイルクローズ
	//-------------------------------------------------
	fclose(fpTrain);
	//-------------------------------------------------
	//	メモリ解放
	//-------------------------------------------------
	free(pFileList);
	free(ppfileNames);
	free(pNoiseSoundData);
	return TRUE;
}

//=====================================================================================
// モデルの学習を実行する
//=====================================================================================
bool_t
performModelTraining(
	uint32_t*	pModelImage,					//学習モデルイメージ
	uint32_t	sizeOfModelImageIn32BitWord,	//モデルサイズ
	char*		pBestModelFileName,				//最小損失モデルを保存するファイル名									
	char*		pTrainingFileName,				//学習ファイル名
	uint32_t	spectrumDim,					//スペクトル次元
	uint32_t	numberOfEpochs,					//epoch数
	uint32_t	batchSize,						//バッチサイズ
	flt32_t		lammda_csmsel,					//MSE損失係数
	flt32_t		lammda_scl,						//SC損失係数
	flt32_t		lammda_lmstftl)					//LMSTFT損失係数
{
	//情報表示
	char		strInformation[200];
	//=============================================================================
	// 
	// モデルの構築と設定
	// 
	//=============================================================================
	//-----------------------------------------------------------------------------
	//
	//-----------------------------------------------------------------------------
	bool_t		fEnableLearning = TRUE;	//逆伝播可能条件でモデルを構築する
	uint32_t	numberOfBackPropagationLayers = 0;	//全てのレイヤーを対象とする
	//-----------------------------------------------------------------------------
	//モデル構築
	//-----------------------------------------------------------------------------
	uint32_t	modelWorkAreaSizeIn32BitWord = SequentialNet_getSizeIn32BitWord(pModelImage, fEnableLearning, NEURAL_NET_OPTIMIZER_ADAM, numberOfBackPropagationLayers);
	if (modelWorkAreaSizeIn32BitWord == 0) {
		printf("error, obtaining work area size\n");
		return FALSE;
	}
	sprintf(strInformation, "work area size for training (byte) : %d\n", modelWorkAreaSizeIn32BitWord * sizeof(uint32_t));
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	uint32_t* pSequentialModelWorkArea = (uint32_t*)malloc(sizeof(uint32_t) * modelWorkAreaSizeIn32BitWord);
	if (pSequentialModelWorkArea == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	handle_t	hModel = SequentialNet_construct(pModelImage, fEnableLearning, batchSize, NEURAL_NET_OPTIMIZER_ADAM, numberOfBackPropagationLayers, pSequentialModelWorkArea, modelWorkAreaSizeIn32BitWord);
	if (hModel == NULL) {
		printf("error, constructing sequential model\n");
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	//パラメタ初期化
	//-----------------------------------------------------------------------------
	bool_t fStatus = SequentialNet_initializeParameter(hModel);
	if (fStatus == FALSE) {
		printf("error, initializing parameters\n");
		return FALSE;
	}
	//-------------------------------------------------
	//層数を取得
	//-------------------------------------------------
	uint32_t numOfLayers = 0;
	SequentialNet_getNumberOfLayers(hModel, &numOfLayers);
	//---------------------------------------------
	//残渣接続
	//---------------------------------------------
	handle_t hSenderLayer;
	handle_t hReceiverLayer;
	ResidualConnectionSenderInterface	senderInterface;
	for (uint32_t i = 0; i < numOfLayers; i++) {
		NetLayerType layerType;
		SequentialNet_getLayerType(hModel, i, &layerType);
		if (layerType == NET_LAYER_RESIDUAL_CONNECTION_SENDER) {
			SequentialNet_getLayerHandle(hModel, i, &hSenderLayer);
			fStatus = NeuralNetLayerResidualConnectionSender_getSenderInterface(hSenderLayer, &senderInterface);
			if (fStatus == FALSE) {
				sprintf(strInformation, "error in obtaining sender residual connection sender funcTable : %d\n", i);
				SAVE_LOG_WITHOUT_RETURN(strInformation);
				break;
			}
			for (uint32_t j = i + 1; j < numOfLayers; j++) {
				SequentialNet_getLayerType(hModel, j, &layerType);
				if (layerType == NET_LAYER_RESIDUAL_CONNECTION_RECEIVER) {
					SequentialNet_getLayerHandle(hModel, j, &hReceiverLayer);
					fStatus = senderInterface.pSetReceiver(hSenderLayer, hReceiverLayer);
					if (fStatus == TRUE) {
						sprintf(strInformation, "residual connection : %d->%d\n", i, j);
						SAVE_LOG_WITHOUT_RETURN(strInformation);
						break;
					}
				}
			}
		}
	}
	//-----------------------------------------------------------------------------
	//モデルデータの入力次元を取得
	//-----------------------------------------------------------------------------
	uint32_t	inputHeight = 0;
	uint32_t	inputWidth = 0;
	uint32_t	inputChannel = 0;
	fStatus = SequentialNet_getInputShape(hModel, &inputHeight, &inputWidth, &inputChannel);
	if (fStatus == FALSE) {
		printf("error, obtaining input shape\n");
		return FALSE;
	}
	uint32_t	inputDim = inputHeight * inputWidth * inputChannel;
	//-----------------------------------------------------------------------------
	//モデルデータの出力次元を取得
	//-----------------------------------------------------------------------------
	uint32_t	outputHeight = 0;
	uint32_t	outputWidth = 0;
	uint32_t	outputChannel = 0;
	fStatus = SequentialNet_getOutputShape(hModel, &outputHeight, &outputWidth, &outputChannel);
	if (fStatus == FALSE) {
		printf("error, obtaining output shape\n");
		return FALSE;
	}
	uint32_t	outputDim = outputHeight * outputWidth * outputChannel;
	//=============================================================================
	// 
	//　学習
	// 
	//=============================================================================
	//-----------------------------------------------------------------------------
	//誤差逆伝播計算用バッファ確保
	//-----------------------------------------------------------------------------
	flt32_t* pPredictedValueArray = (flt32_t*)malloc(sizeof(flt32_t) * outputDim);
	flt32_t* pDLossArray = (flt32_t*)malloc(sizeof(flt32_t) * outputDim);
	if (pPredictedValueArray == NULL || pDLossArray == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	//work area
	//-----------------------------------------------------------------------------
	flt32_t* pAmplitudeSpectrumArray = (flt32_t*)malloc(sizeof(flt32_t) * outputDim);
	if (pAmplitudeSpectrumArray == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	// best model
	//-----------------------------------------------------------------------------
	uint32_t	epochBest = 0;
	flt32_t		lossBest = 1.0e10;
	uint32_t*	pBestModelImage = (uint32_t*)malloc(sizeof(uint32_t) * sizeOfModelImageIn32BitWord);
	if (pBestModelImage == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	//教師データファイルオープン
	//-----------------------------------------------------------------------------
	FILE* pf_trainData = fopen(pTrainingFileName, "rb");
	if (pf_trainData == NULL) {
		printf("file open error : %s\n", pTrainingFileName);
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	//教師データバッファ確保
	//-----------------------------------------------------------------------------
	uint32_t singleTrainData = 2 * (spectrumDim * 2);
	flt32_t* pTrainingData = (flt32_t*)malloc(sizeof(flt32_t) * singleTrainData);
	if (pTrainingData == NULL) {
		return FALSE;
	}
	//-----------------------------------------------------------------------------
	//教師データ個数カウント
	//-----------------------------------------------------------------------------
	uint32_t nTrainData = 0;
	while (1) {
		size_t sizeRead = fread(pTrainingData, sizeof(uint32_t), singleTrainData, pf_trainData);
		if (sizeRead != singleTrainData) {
			//ファイル終端
			break;
		}
		nTrainData++;
	}
	//ファイルポインタを先頭に戻す
	fseek(pf_trainData, 0, SEEK_SET);
	//学習データ数
	sprintf(strInformation, "train data : %d\n", nTrainData);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	//-----------------------------------------------------------------------------
	//学習と進捗状況表示
	//-----------------------------------------------------------------------------
	sprintf(strInformation, "epochs : %u\n", numberOfEpochs);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "epoch \t loss(total)\t loss(csmse)\t loss(sc)\t loss(lmstft)\t model\n");
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	for (uint32_t epoch = 1; epoch <= numberOfEpochs; epoch++) {
		//-------------------------------------------------------------------------
		//学習測定値初期化
		//-------------------------------------------------------------------------
		uint32_t trainCounter = 0;
		SpectralLossMonitor lossMonitor = { 0.0f,0.0f,0.0f,0.0f };
		//-------------------------------------------------------------------------
		//学習データ全てを利用して学習
		//-------------------------------------------------------------------------
		fseek(pf_trainData, 0, SEEK_SET);
		for (uint32_t iData = 0; iData < nTrainData; iData++) {
			//-------------------------------------------------------------------------
			//単学習データ読み込み
			//-------------------------------------------------------------------------
			size_t sizeRead = fread(pTrainingData, sizeof(flt32_t), singleTrainData, pf_trainData);
			if (sizeRead != singleTrainData) {
				//ファイル終端で終了　次のepochに移動
				sprintf(strInformation, "epoch %u終了\t%u\t", epoch, trainCounter);
				SAVE_LOG_WITHOUT_RETURN(strInformation);
				break;
			}
			//-------------------------------------------------------------------------
			//入力データと教師データ
			//-------------------------------------------------------------------------
			flt32_t* pTrainSpectrumHead = pTrainingData;
			flt32_t* pTrainTeacherHead = pTrainingData + inputDim;
			//-------------------------------------------------------------------------
			//学習数カウント
			//-------------------------------------------------------------------------
			trainCounter++;
			//-------------------------------------------------------------------------
			// 
			//順伝搬
			// 
			//-------------------------------------------------------------------------
			fStatus = SequentialNet_predict(hModel, pTrainSpectrumHead, inputDim);
			if (fStatus == FALSE) {
				printf("error, performing prediction\n");
				return FALSE;
			}
			//-------------------------------------------------------------------------
			//予測値を得る
			//-------------------------------------------------------------------------
			for (uint32_t i = 0; i < outputDim; i++) {
				flt32_t	predectedValue;
				fStatus = SequentialNet_getPrediction(hModel, i, &predectedValue);
				if (fStatus == FALSE) {
					printf("error, getting prediction value\n");
					return FALSE;
				}
				pPredictedValueArray[i] = predectedValue;
			}
			//-------------------------------------------------------------------------
			// 
			//損失値と逆伝搬値を得る
			// 
			//-------------------------------------------------------------------------
			SpectralLossMonitor singlLossMonitor = { 0.0f,0.0f,0.0f,0.0f };
			complexSpectralLoss(
				outputDim,
				lammda_csmsel,
				lammda_scl,
				lammda_lmstftl,
				pTrainTeacherHead,
				pPredictedValueArray,		//ネットワーク出力値
				pAmplitudeSpectrumArray,	//一時計算用に利用されるバッファ　次元outputDim
				&singlLossMonitor,
				pDLossArray);
			//---------------------------------------------
			//学習測定値の累積
			//---------------------------------------------
			lossMonitor.lossTotal	+= singlLossMonitor.lossTotal;
			lossMonitor.lossMse		+= singlLossMonitor.lossMse;
			lossMonitor.lossSc		+= singlLossMonitor.lossSc;
			lossMonitor.lossLmstft	+= singlLossMonitor.lossLmstft;
			//-------------------------------------------------------------------------
			// 
			//誤差逆伝搬
			// 
			//-------------------------------------------------------------------------
			fStatus = SequentialNet_fit(hModel, pDLossArray, outputDim);
			if (fStatus == FALSE) {
				printf("error, fitting\n");
				return FALSE;
			}
		}
		//-----------------------------------------------------------------------------
		//学習進行状況表示
		//-----------------------------------------------------------------------------
		if (trainCounter > 0) {
			lossMonitor.lossTotal	/= (flt32_t)trainCounter;
			lossMonitor.lossMse		/= (flt32_t)trainCounter;
			lossMonitor.lossSc		/= (flt32_t)trainCounter;
			lossMonitor.lossLmstft	/= (flt32_t)trainCounter;
			//---------------------------------------------
			// best model
			//---------------------------------------------
			if (lossBest > lossMonitor.lossTotal) {
				lossBest = lossMonitor.lossTotal;
				epochBest = epoch;
				self_memcpy(pBestModelImage, pModelImage, sizeof(uint32_t) * sizeOfModelImageIn32BitWord);
				FILE* pf_model = fopen(pBestModelFileName, "wb");
				if (pf_model == NULL) {
					printf("creating best model file failed\n");
					return FALSE;
				}
				else {
					fwrite(pBestModelImage, sizeof(uint32_t), sizeOfModelImageIn32BitWord, pf_model);
					fclose(pf_model);
				}
				sprintf(strInformation, "%u\t%7.4e\t%7.4e\t%7.4e\t%7.4e\tsaved\n", epoch, lossMonitor.lossTotal,lossMonitor.lossMse,lossMonitor.lossSc, lossMonitor.lossLmstft);
				SAVE_LOG_WITHOUT_RETURN(strInformation);
			}
			else {
				sprintf(strInformation, "%u\t%7.4e\t%7.4e\t%7.4e\t%7.4e\n", epoch, lossMonitor.lossTotal, lossMonitor.lossMse, lossMonitor.lossSc, lossMonitor.lossLmstft);
				SAVE_LOG_WITHOUT_RETURN(strInformation);
			}
		}
	}
	fclose(pf_trainData);
	//=============================================================================
	//メモリ解放
	//=============================================================================
	free(pSequentialModelWorkArea);
	free(pTrainingData);
	free(pPredictedValueArray);
	free(pDLossArray);
	free(pAmplitudeSpectrumArray);
	free(pBestModelImage);
	return TRUE;
}

//=====================================================================================
// 雑音重畳音声の生成とモデルによる雑音低減音声の生成
//=====================================================================================
bool_t
performNoiseSuppression(
	char*		pModelFileName,					//モデルファイル名
	char*		pSoundFileName,					//音声ファイル名
	char*		pNoiseSoundFileName,			//重畳ノイズサウンドファイ名
	char*		pNoiseSuperposedSoundFileName,	//生成されるノイズ重畳サウンドファイル名
	char*		pNoiseSuppresedSoundFileName,	//生成されるモデルによってノイズサプレッションされたサウンドファイル名
	uint32_t	soundFrameLength,				//FFT長
	uint32_t	nInputFrames,					//入力フレーム数
	uint32_t	nOutputFrames,					//出力フレーム数
	flt32_t		signalFactor,					//音声信号係数
	flt32_t		noiseFactor,					//ノイズ重畳係数
	uint32_t	lowFreqCuttingIndex,			//低周波カットするスペクトルのインデックス値
	flt32_t		complexSpectrumScalingFactor,	//FFT後のスペクトルに乗算する係数
	flt32_t		signalCreatingFactor)			//音声生成後に乗算するスケーリング値
{
	char strInformation[200];
	//================================================================
	//	Model 構築
	//================================================================
	//-------------------------------------------------
	//-------------------------------------------------
	//	モデルファイルオープン
	//-------------------------------------------------
	FILE* fp = fopen(pModelFileName, "rb");
	if (fp == NULL) {
		printf("file open error : % s\n", pModelFileName);
		return FALSE;
	}
	//-------------------------------------------------
	//	データサイズ取得
	//-------------------------------------------------
	fseek(fp, 0, SEEK_END);
	uint32_t fileSizeInByte = ftell(fp);
	uint32_t modelSizeIn32BitWord = fileSizeInByte / sizeof(uint32_t);
	//-------------------------------------------------
	//	モデルデータ読み込み
	//-------------------------------------------------
	fseek(fp, 0, SEEK_SET);
	uint32_t* pModel = (uint32_t*)malloc(sizeof(uint32_t) * modelSizeIn32BitWord);
	if (pModel == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	fread(pModel, sizeof(uint32_t), modelSizeIn32BitWord, fp);
	//-------------------------------------------------
	//	ファイルクローズ
	//-------------------------------------------------
	fclose(fp);
	//================================================================
	//学習しないので以下のパラメタは利用しない
	//================================================================
	bool_t fEnableLearning = FALSE;
	uint32_t numberOfBackPropagationLayers = 0;
	NeuralNetOptimizerType optimizer = NEURAL_NET_OPTIMIZER_ADAM;
	uint32_t batchSize = 0;
	//================================================================
	//モデル構築
	//================================================================
	uint32_t modelWorkAreaSizeIn32BitWord = SequentialNet_getSizeIn32BitWord(pModel, fEnableLearning, NEURAL_NET_OPTIMIZER_ADAM, numberOfBackPropagationLayers);
	if (modelWorkAreaSizeIn32BitWord == 0) {
		printf("error, obtaining work area size\n");
		return FALSE;
	}
	sprintf(strInformation, "work area size for prediction (byte) : %d\n", modelWorkAreaSizeIn32BitWord * sizeof(uint32_t));
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	uint32_t* pSequentialModelWorkArea = (uint32_t*)malloc(sizeof(uint32_t) * modelWorkAreaSizeIn32BitWord);
	if (pSequentialModelWorkArea == NULL) {
		printf("error, obtaining work area\n");
		return FALSE;
	}
	handle_t hModel = SequentialNet_construct(pModel, fEnableLearning, batchSize, optimizer, numberOfBackPropagationLayers, pSequentialModelWorkArea, modelWorkAreaSizeIn32BitWord);
	if (hModel == NULL) {
		printf("error, constructing sequential model\n");
		return FALSE;
	}
	//================================================================
	// 総層数
	//================================================================
	uint32_t numOfLayers;
	SequentialNet_getNumberOfLayers(hModel, &numOfLayers);
	//================================================================
	//レイヤー接続設定:順接続
	//================================================================
	for (uint32_t i = 0; i < numOfLayers; i++) {
		handle_t hSenderLayer;
		handle_t hReceiverLayer;
		ResidualConnectionSenderInterface	senderInterface;
		NetLayerType layerType;
		SequentialNet_getLayerType(hModel, i, &layerType);
		if (layerType == NET_LAYER_RESIDUAL_CONNECTION_SENDER) {
			SequentialNet_getLayerHandle(hModel, i, &hSenderLayer);
			bool_t fStatus = NeuralNetLayerResidualConnectionSender_getSenderInterface(hSenderLayer, &senderInterface);
			if (fStatus == FALSE) {
				sprintf(strInformation, "error in obtaining sender residual connection sender interface : %d\n", i);
				SAVE_LOG_WITHOUT_RETURN(strInformation);
				break;
			}
			for (uint32_t j = i + 1; j < numOfLayers; j++) {
				SequentialNet_getLayerType(hModel, j, &layerType);
				if (layerType == NET_LAYER_RESIDUAL_CONNECTION_RECEIVER) {
					SequentialNet_getLayerHandle(hModel, j, &hReceiverLayer);
					fStatus = senderInterface.pSetReceiver(hSenderLayer, hReceiverLayer);
					if (fStatus == TRUE) {
						sprintf(strInformation, "residual connection : %d -> %d\n", i, j);
						SAVE_LOG_WITHOUT_RETURN(strInformation);
						break;
					}
				}
			}
		}
	}
	//-------------------------------------------
	// パラメタ
	//-------------------------------------------
	uint32_t spectrumDim = soundFrameLength / 2;
	uint32_t soundFrameShift = soundFrameLength / 2;
	//-------------------------------------------------
	//	FFT
	//-------------------------------------------------
	uint32_t	workAreaSizeIn32BitWord = FFTEngine_getSizeIn32BitWord(soundFrameLength, FFT_WINDOW_FUNCTION_TYPE_HANNING);
	uint32_t* pFFTEngineWorkArea = (uint32_t*)malloc(sizeof(uint32_t) * workAreaSizeIn32BitWord);
	if (pFFTEngineWorkArea == NULL) {
		return FALSE;
	}
	FFTEngineHandle hFFTEngine = FFTEngine_construct(soundFrameLength, FFT_WINDOW_FUNCTION_TYPE_HANNING, pFFTEngineWorkArea, workAreaSizeIn32BitWord);
	flt32_t* pRealPartSignal = (flt32_t*)malloc(sizeof(flt32_t) * soundFrameLength);
	flt32_t* pImagPartSignal = (flt32_t*)malloc(sizeof(flt32_t) * soundFrameLength);
	if (pRealPartSignal == NULL || pImagPartSignal == NULL) {
		return FALSE;
	}
	//-------------------------------------------------
	//	ノイズサウンド読み込み
	//------------------------------------------------
	WavFmt fmt = { 0 };
	int16_t* pNoiseSoundData = NULL;
	size_t num_noise_samples = 0;
	bool_t fStatus = read_wav_16bit(pNoiseSoundFileName, &fmt, &pNoiseSoundData, &num_noise_samples);
	if (fStatus == FALSE) {
		//error
		printf("file open error : % s\n", pNoiseSoundFileName);
		return FALSE;
	}
	//-------------------------------------------------
	//	音声データ読み込み
	//------------------------------------------------
	int16_t* pSoundData = NULL;
	size_t num_samples = 0;
	fStatus = read_wav_16bit(pSoundFileName, &fmt, &pSoundData, &num_samples);
	if (fStatus == FALSE) {
		//error
		printf("file open error : % s\n", pSoundFileName);
		return FALSE;
	}
	//-------------------------------------------
	// ノイズ重畳音声データバッファ
	//-------------------------------------------
	int16_t* pNoiseSuperposedSoundData = (int16_t*)malloc(sizeof(int16_t) * num_samples);
	if (pNoiseSuperposedSoundData == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	//------------------------------------------------------------------------
	//　総フレーム数
	//------------------------------------------------------------------------
	uint32_t nSpectrumFrames = (num_samples - soundFrameLength) / soundFrameShift;
	//-----------------------------------------------
	//	音声データにノイズを重畳する
	//-----------------------------------------------
	uint32_t noiseIndex = 0;
	for (uint32_t k = 0; k < num_samples; k++) {
		noiseIndex = noiseIndex % num_noise_samples;
		flt32_t Noise = noiseFactor		* (flt32_t)pNoiseSoundData[noiseIndex];
		flt32_t Voice = signalFactor	* (flt32_t)pSoundData[k];
		Voice = Voice + Noise;
		if (Voice < -32767) {
			Voice = -32767;
		}
		if (Voice > 32767) {
			Voice = 32767;
		}
		pNoiseSuperposedSoundData[k] = (int16_t)Voice;
		noiseIndex++;
	}
	//-------------------------------------------------
	//	サンプリング周波数
	//-------------------------------------------------
	uint32_t samplingRatio = 16000;
	//-------------------------------------------
	// ノイズ重畳音声保存
	//-------------------------------------------
	fStatus = write_wav_16bit(pNoiseSuperposedSoundFileName, samplingRatio, 1, pNoiseSuperposedSoundData, num_samples);
	if (fStatus == FALSE) {
		printf("error in creating wave file\n");
		return FALSE;
	}
	sprintf(strInformation, "noise superposed sound file created : % s\n", pNoiseSuperposedSoundFileName);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	//-------------------------------------------------
	//	複素スペクトルバッファの確保
	//-------------------------------------------------
	flt32_t** ppComplexSpectrumSequenceArray = (flt32_t**)malloc(sizeof(flt32_t*) * nSpectrumFrames);
	for (uint32_t j = 0; j < nSpectrumFrames; j++) {
		ppComplexSpectrumSequenceArray[j] = (flt32_t*)malloc(sizeof(flt32_t) * nInputFrames * 2 * spectrumDim);
	}
	//------------------------------------------------------------------------
	//　複素スペクトル
	//------------------------------------------------------------------------
	uint32_t spectrumCounter = computeComplexSpectrum(
		soundFrameLength,
		soundFrameShift,
		nInputFrames,
		nOutputFrames,
		lowFreqCuttingIndex,
		pNoiseSuperposedSoundData,	// noisy sound
		num_samples,
		complexSpectrumScalingFactor,
		ppComplexSpectrumSequenceArray,
		NULL);
	//------------------------------------------------------------------------
	//　複素スペクトル
	//------------------------------------------------------------------------
	uint32_t soundBufferSize = nSpectrumFrames * soundFrameShift + soundFrameShift;
	int16_t* pCreatedSoundBuffer = (int16_t*)malloc(soundBufferSize * sizeof(int16_t));
	if (pCreatedSoundBuffer == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	zero_memset(pCreatedSoundBuffer, soundBufferSize * sizeof(int16_t));
	//------------------------------------------------------------------------
	//　予測値バッファ
	//------------------------------------------------------------------------
	flt32_t* pPredictedValueArray = (flt32_t*)malloc(sizeof(flt32_t) * soundFrameLength);
	if (pPredictedValueArray == NULL) {
		printf("memory allocation failed\n");
		return FALSE;
	}
	//------------------------------------------------------------------------
	//　予測波形生成
	//------------------------------------------------------------------------
	uint32_t frameCounter = 0;
	for (uint32_t j = 0; j < spectrumCounter; j++) {
		flt32_t* pComplexSpectrumSequence = ppComplexSpectrumSequenceArray[j];
		//-------------------------------------------------------------------------
		// 予測
		//-------------------------------------------------------------------------
		fStatus = SequentialNet_predict(hModel, pComplexSpectrumSequence, nInputFrames * spectrumDim * 2);
		if (fStatus == FALSE) {
			printf("error, performing prediction\n");
			return FALSE;
		}
		//-------------------------------------------------------------------------
		// 予測値取得(最終フレーム)
		//-------------------------------------------------------------------------
		uint32_t last_frame_offset = (nOutputFrames - 1) * spectrumDim * 2;
		for (uint32_t i = 0; i < soundFrameLength; i++) {
			flt32_t		predectedValue;
			uint32_t	iLastFrameSpectrum = last_frame_offset + i;
			fStatus = SequentialNet_getPrediction(hModel, iLastFrameSpectrum, &predectedValue);
			if (fStatus == FALSE) {
				printf("error, getting prediction value\n");
				return FALSE;
			}
			pPredictedValueArray[i] = predectedValue;
		}
		//------------------------------------------------------------------------
		//　複素スペクトル
		//------------------------------------------------------------------------
		for (uint32_t k = 0; k < soundFrameLength; k++) {
			pRealPartSignal[k] = 0.0f;
			pImagPartSignal[k] = 0.0f;
		}
		for (uint32_t k = 0; k < soundFrameLength / 2; k++) {
			pRealPartSignal[k] = pPredictedValueArray[2 * k];
			pImagPartSignal[k] = pPredictedValueArray[2 * k + 1];
		}
		//------------------------------------------------------------------------
		// 折り返し処理　
		//------------------------------------------------------------------------
		pRealPartSignal[soundFrameLength / 2] = pRealPartSignal[soundFrameLength / 2 - 1];
		pImagPartSignal[soundFrameLength / 2] = -1.0f * pImagPartSignal[soundFrameLength / 2 - 1];
		for (uint32_t k = 1; k < soundFrameLength / 2; k++) {
			pRealPartSignal[soundFrameLength - k] = pRealPartSignal[k];
			pImagPartSignal[soundFrameLength - k] = -1.0f * pImagPartSignal[k];
		}
		//------------------------------------------------------------------------
		// FFT
		//------------------------------------------------------------------------
		FFTEngine_perform(hFFTEngine, pRealPartSignal, pImagPartSignal, soundFrameLength, FFT_TYPE_INVERSE, FALSE); // window不使用
		//------------------------------------------------------------------------
		// 波形生成
		//------------------------------------------------------------------------
		for (uint32_t k = 0; k < soundFrameLength; k++) {
			flt32_t signal = pRealPartSignal[k] * signalCreatingFactor;
			if (signal > 32767.0f) {
				signal = 32767.0f;
			}
			if (signal < -32767.0f) {
				signal = -32767.0f;
			}
			pCreatedSoundBuffer[frameCounter * soundFrameShift + k] += (int16_t)signal;
		}
		//処理フレーム数
		frameCounter++;
	}
	//-------------------------------------------
	// ノイズキャンセル音声保存
	//-------------------------------------------
	fStatus = write_wav_16bit(pNoiseSuppresedSoundFileName, samplingRatio, 1, pCreatedSoundBuffer, (nSpectrumFrames - 1) * soundFrameShift);
	if (fStatus == FALSE) {
		printf("error in creating wave file\n");
	}
	sprintf(strInformation, "noise suppresed sound file created : % s\n", pNoiseSuppresedSoundFileName);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	//-------------------------------------------
	// メモリ開放
	//-------------------------------------------
	free(pSequentialModelWorkArea);
	free(pNoiseSoundData);
	free(pNoiseSuperposedSoundData);
	free(pCreatedSoundBuffer);
	free(pPredictedValueArray);
	free(pSoundData);
	for (uint32_t j = 0; j < nSpectrumFrames; j++) {
		free(ppComplexSpectrumSequenceArray[j]);
	}
	free(ppComplexSpectrumSequenceArray);
	free(pFFTEngineWorkArea);
	free(pRealPartSignal);
	free(pImagPartSignal);
	free(pModel);
	return TRUE;
}

