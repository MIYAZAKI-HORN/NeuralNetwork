//**********************************************************************************
//
//	自作ニューラルネットワークプログラム利用サンプルプログラム（Noise Suppressor）
//　**** Noise suppressor neural network : U-Net + Multi-Head Self-Attention ***
//　**** Noise suppressor loss function  : Mean Square Error + Spectral Convergence + Log Magnitude STFT ***
// 
//	【内容】
//	C言語記述の自作ニューラルネットワークに新しくMulti-head self-attention層を実装しました。
//  この層の実用例としてNoise suppressor向けU-Netタイプのニューラルネットワークを作成し、
//　このボトルネック部にMulti-Head Self-Attention（MHSA）を配置しました。
//　損失計算アルゴリズムとしては、Mean Square ErrorとSpectral ConvergenceおよびLog Magnitude STFTを利用しました。
//
//　このサンプルでは、以下を実装しています。
//　１．学習データ作成
//　　　クリーン音声データとこれにノイズを重畳したものを用いて、クリーン複素スペクトルとノイズ重畳複素スペクトルの学習データを作成します。
//　２．U-Net＋MHSAネットワークの生成と学習
//　　　ネットワーク定義ファイルを読み込み、上記ニューラルネットワークを構築して、上記学習データで学習します。
//　３．性能確認
//　　　クリーン音声データにノイズを重畳したものを、このネットワークに入力し、ノイズサプレッション複素スペクトルを予測し、
//　　　これを逆フーリエ変換して、ノイズ低減音声データを作成します。
// 
//　【実装したMulti-Head Self-Attention（MHSA）アルゴリズム】
//　　　MHSAは、入力系列（単語トークンや画像パッチ・画素トークンなど）内の各要素が「他のどの要素にどれくらい注目すべきか」を複数の視点（ヘッド）で並列に計算し、
//　　　文脈や長距離依存関係を捉えるメカニズムで、Transformerの中核アルゴリズムです。Single - Headよりも多様な関係性を同時に学習できる点が特徴です。
//　　　入力系列とその各要素（特徴量）をセット（sequence_length×element_number）としているため、３次元入力に対し、以下の三つのモードを用意しました。
//　　　これは、今回ご紹介するノイズサプレッションのソリューション以外のソリューションで利用されることを想定したためです。
//　１．SELF_ATTENTION_MODE_SPATIAL_2D
//　　　H x W全体をシーケンスとみなすアテンション。
//　　　H x Wのサイズが大きいと演算量やメモリが大きくなります。
//　　　出力形状は、H x W x dim_vです。ここで、dim_vはValueの次元です。
//　２．SELF_ATTENTION_MODE_CHANNEL
//　　　チャネル方向を対象としたチャンネルアテンション。
//　　　演算量を削減するためのモードで、チャンネルをsequenceとしてとらえ、各チャネル（特徴マップ）全体の平均値をとり(global average pooling)、
//　　　そのチャネルが画像全体でどれだけ強く反応しているかを要約して、チャネルごとの重要度（重み）を学習します。
//　　　本来のAttention層の出力形状は、V（Value）の次元をdim_vとすると、sequence_length（channel） x dim_vになりますが、dim_vをH x Wと同一とした場合は、
//　　　出力形状を入力形状と同じにしています。これは、元の空間を意識したものです。
//　　　それ以外は、1 x dim_v x channelの形状です。
//　３．SELF_ATTENTION_MODE_AXIS
//　　　軸方向に限定したアテンション。
//　　　Hが1以上の場合は、HをsequenceとしW x Cを特徴量とします。出力形状は、H x dim_v x 1としています。
//　　　Hが1の場合は、WをsequenceとしCを特徴量とします。出力形状は、1 x W x dim_vとしています。
//　
//　【ニューラルネットワーク構造】
//　　　H x W x Cの入力を、1(frame) x 256(spectrum)x 2(real, imag)とし、ボトルネックにSELF_ATTENTION_MODE_SPATIAL_2DモードのMHSAを配置しています。
//　　　畳み込み層（Conv）は局所的な周波数帯域の特徴を捉えるのが得意ですが、「基本周波数とその倍音（離れた周波数ビン同士の関係）」や
//　　　「広帯域にまたがるノイズパターン」のような長距離依存関係を捉えるのが苦手なため、
//　　　「U-Netのボトルネック（圧縮された表現）にMHSAを置くことで、計算量を抑えつつ周波数全体の大域的な相関を捉えられる」ことを狙いとしています。
//　　　ニューラルネットワークは、定義テキストファイルに記述されており、このテキストを読み込んで構築されるようになっています。
// 
//　【ノイズサプレッション損失計算】
//　１．Mean Square Error（MSE）
//　　　スペクトルの直交座標系(実部・虚部)における全体の誤差を直接得るためのメインの損失関数として利用しています。
//　　　ニューラルネットワークに入力するスペクトルの振幅をO(1)程度としているため、損失関数の係数を大きな値に設定して利用しています。
//　２．Spectral Convergence（SC）
//　　　スペクトルの全体的な差分を全体のエネルギーで割る形を損失とするため、音量に左右されすにハーモニクス全体のバランスを整えます。
//　　　音量にかかわらないため、MSEとの比較で、かなり小さな損失係数で利用しています。大きすぎるとノイズサプレッション性能は向上しますが、音質が劣化します。
//　３．Log Magnitude STFT（LMSTFT）
//　　　人間の耳の対数特性に合わせ、高周波や子音の誤差を相対的に大きく評価する損失関数です。音質のこもり感を解消するために利用しています。
//　　　MSEとの比較で、log計算のフロア値を大きめにし、小さな損失係数で利用しています。強すぎると、音質が劣化するためです。
// 
//　【学習データ】
//　１．クリーン音声データ
//　　　https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757からダウンロードした、clean_testset_wavを16kHz
//　　　にダウンサンプリングしたデータを利用させていただいています。
//　　　音声データのライセンスは、Creative Commons License: Attribution 4.0 International　http://creativecommons.org/licenses/by/4.0/legalcode
//　　　となっています。
//　２．ノイズデータ
//　　　建築現場ノイズ：https://pixabay.com/sound-effects/search/impact/?theme=cityからダウンロードしたノイズデータです。
//　　　ドローンノイズ：ドローンに搭載されたマイクで実録したノイズデータです。
//　３．学習データ作成方法
//　　　リストファイル（テキスト）に記述されているクリーン音声ファイル名からクリーン音声データを読み込み、これに複数のスケーリング係数
//　　　を乗算した音声データに、ノイズデータにノイズ係数を乗算したノイズを重畳し、フーリエ変換して複素スペクトルを作成します。
//　　　入力データとして、ノイズ重畳音声のスペクトル、教師データとして、クリーン音声の複素スペクトルとしています。
//..................................................................................
//
//	実装：
//	アルゴリズムの詳細は、NoiseSuppressorModules.cに記述されています。
// 
//**********************************************************************************
#include "NeuralNetModelConstructor.h"
#include "NoiseSuppressorModules.h"
#include "LOG_Function.h"

int main(int argc, char* argv[])
{
	//=============================================================================
	// ファイル定義
	//=============================================================================
	char trainingVoiceFileList[]			= "..\\Data\\NoiseSuppression\\VoiceFileList.txt";					//学習音声ファイルリスト
	char testSoundFileName[]				= "..\\Data\\NoiseSuppression\\voice\\16000Hz p232_023.wav";		//ノイズを重畳してノイズ抑制性能を試すためのクリーン音声データファイル
	char modelDefinitionFileName[]			= ".\\Network\\NS_UNET_MHSA.txt";									//ニューラルネットワークモデルファイル
	char noiseSoundFile[]					= "..\\Data\\NoiseSuppression\\noise\\ConstructionSiteNoise.wav";	//学習および性能確認に利用するノイズファイル
	char logFilename[]						= ".\\result\\NS_UNET_MHSA.txt";									//ログファイル
	char trainingFile[]						= ".\\result\\NS_train.flt";										//作成（利用）される学習データファイル
	char modelFileName[]					= ".\\result\\NS_UNET_MHSA.nnm";									//作成（利用）されるモデルファイル
	char noiseSuperposedSoundFileName[]		= ".\\result\\NoisySound.wav";										//性能確認する際にクリーン音声にノイズ重畳された音声を保存するファイル
	char noiseSuppressedSoundFileName[]		= ".\\result\\NoiseSuppressedSound.wav";							//ノイズ重畳された音声にノイズ抑制を適用した音声を保存するファイル
	//
	bool_t fStatus;
	char strInformation[200];
	fStatus = OPEN_LOG_FILE(logFilename);
	//=============================================================================
	// 音声処理パラメタ
	//=============================================================================
	uint32_t	soundFrameLength = 512;							//FFT長
	uint32_t	spectrumDim = soundFrameLength / 2;				//スペクトル次数
	uint32_t	nInputFrames = 1;								//入力フレーム数
	uint32_t	nOutputFrames = 1;								//出力フレーム数
	uint32_t	lowFreqCuttingIndex = 3;						//低周波カット
	flt32_t		complexSpectrumScalingFactor = 0.01;			//複素スペクトル作成時に利用する係数
	bool_t		fShuffling = TRUE;								//1音声データにおいてデータをシャッフルする
	uint32_t	maxTrainingSoundFiles = 60;						//最大学習音声データファイル数
	uint32_t	nVoiceScalingFactors = 3;						//voiceScalingFactorsの配列数
	flt32_t		voiceScalingFactors[3] = {0.2f,0.4f,0.8f};		//音声データにそれぞれの係数をかけて振幅の異なった音声データとする、
	flt32_t		trainingNoiseFactor = 0.8f;						//音声データにノイズを重畳する際にノイズデータに乗算する係数
	flt32_t		lammda_csmsel = 100.0f;							//Mean Square Error損失係数
	flt32_t		lammda_scl = 0.0001f;							//Spectral Convergence損失係数
	flt32_t		lammda_lmstftl = 0.001f;						//Log Magnitude STFT損失係数
	uint32_t	numberOfEpochs = 400;							//学習エポック数
	uint32_t	batchSize = 100;								//学習バッチサイズ
	flt32_t		soundReconstructionSignalFactor = 1.0f;			//ノイズサプレッション対象の元音声データに乗算する係数
	flt32_t		soundReconstructionNoiseFactor = 0.5f;			//ノイズサプレッション対象の元音声データに、ノイズ重畳する際にノイズデータ乗算する係数
	flt32_t		signalCreatingFactor = 30000.0f;				//モデル出力された複素スペクトルをもとに音声波形を生成する際に、乗算する係数
	//=============================================================================
	// 学習情報表示
	//=============================================================================
	sprintf(strInformation, "network definition: %s\n", modelDefinitionFileName);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "noise sound: %s\n", noiseSoundFile);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "training noise factor: %5.3f\n", trainingNoiseFactor);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	for (uint32_t i = 0; i < nVoiceScalingFactors; i++) {
		sprintf(strInformation, "voice scaling factor : %5.3f\n", voiceScalingFactors[i]);
		SAVE_LOG_WITHOUT_RETURN(strInformation);
	}
	sprintf(strInformation, "lammda_csmsel : %5.3f\n", lammda_csmsel);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "lammda_scl : %5.3e\n", lammda_scl);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "lammda_lmstftl : %5.3e\n", lammda_lmstftl);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "numberOfEpochs : %d\n", numberOfEpochs);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	sprintf(strInformation, "batchSize : %d\n", batchSize);
	SAVE_LOG_WITHOUT_RETURN(strInformation);
	//=============================================================================
	// 
	// *** １．学習データファイル作成 ***
	// 
	// 指定された学習データファイルがない場合、ファイルリストに定義されている
	// ファイルから読み込んだ音声データにノイズファイルから読み込んだノイズデータを重畳し、
	// これを用いて、複素スペクトル学習データを作成します。
	// 
	// ※新たな学習データを作成する場合は、存在する同名の学習データを削除してください。
	// 
	//=============================================================================
	FILE* fpTrain = fopen(trainingFile, "rb");
	if (fpTrain != NULL) {
		sprintf(strInformation, "using : %s\n", trainingFile);
		SAVE_LOG_WITHOUT_RETURN(strInformation);
		fclose(fpTrain);
	}
	else {
		fStatus = createTrainingFile(
			trainingFile,					//生成されるトレーニングファイル名
			trainingVoiceFileList,			//トレーニング音声ファイルリスト
			noiseSoundFile,					//重畳ノイズファイル名
			fShuffling,						//1音声データにおいてデータをシャッフルする
			maxTrainingSoundFiles,			//最大学習音声データファイル数
			soundFrameLength,				//処理フレーム長（FFTするサイズ）
			nInputFrames,					//入力フレーム数
			nOutputFrames,					//出力フレーム数
			nVoiceScalingFactors,			//学習音声に乗算するスケーリング数（下の値の配列数）
			voiceScalingFactors,			//学習音声に乗算するスケーリング値配列
			trainingNoiseFactor,			//ノイズ係数
			lowFreqCuttingIndex,			//低周波カットするスペクトルのインデックス値
			complexSpectrumScalingFactor	//FFT後のスペクトルに乗算する係数
		);
		if (fStatus == FALSE) {
			return -1;
		}
		sprintf(strInformation, "training file created : % s\n", trainingFile);
		SAVE_LOG_WITHOUT_RETURN(strInformation);
	}
	//=============================================================================
	// 
	// ***　２．ニューラルネットワークモデル構築と学習 ***
	// 
	// 指定されたモデルファイルがない場合、モデル定義ファイルを読み込み作成します。
	// さらに、上記指定された学習データにより学習を実施します。
	// 
	// ※新たなモデルを作成、学習する場合は、存在する同名のモデルを削除してください。
	// 
	//=============================================================================
	FILE* pf_model = fopen(modelFileName, "rb");
	if (pf_model != NULL) {
		sprintf(strInformation, "using : % s\n", modelFileName);
		SAVE_LOG_WITHOUT_RETURN(strInformation);
		fclose(pf_model);
	}
	else {
		//=============================================================================
		// 
		// <モデル構築>　モデル定義ファイルを読み込み、モデルイメージを作成します。
		// 
		//=============================================================================
		uint32_t* pModelImage = NULL;
		uint32_t	sizeOfModelImageIn32BitWord = 0;
		fStatus = constructNeuralNetModelByFile(modelDefinitionFileName, &pModelImage, &sizeOfModelImageIn32BitWord,100);
		if (fStatus == FALSE) {
			printf("building model failed : % s\n", modelDefinitionFileName);
			return -2;
		}
		sprintf(strInformation, "model created. size (byte) : %d\n", sizeOfModelImageIn32BitWord * sizeof(uint32_t));
		SAVE_LOG_WITHOUT_RETURN(strInformation);
		//=============================================================================
		// 
		// <モデルの学習> 学習データファイルを用いて学習し、最小損失のモデルをファイルに保存します。
		// 
		//=============================================================================
		SAVE_LOG_WITHOUT_RETURN("model training started.\n");
		fStatus = performModelTraining(
			pModelImage,					//学習モデルイメージ
			sizeOfModelImageIn32BitWord,	//モデルサイズ
			modelFileName,					//最小損失モデルを保存するファイル名
			trainingFile,					//学習ファイル名
			spectrumDim,					//スペクトル次元
			numberOfEpochs,					//epoch数
			batchSize,						//バッチサイズ
			lammda_csmsel,					//MSE損失係数
			lammda_scl,						//SC損失係数
			lammda_lmstftl					//LMSTFT損失係数
		);
		if (fStatus == FALSE) {
			printf("training model failed.\n");
			return -4;
		}
		free(pModelImage);
	}
	//=============================================================================
	// 
	// *** ３．雑音重畳音声の生成とモデルによる雑音低減能力の確認 ***
	// 
	// 指定された音声に、指定されたノイズを重畳し、ノイズ重畳音声ファイルと、
	// ノイズキャンセラーモデルによってノイズサプレッションした音声データファイルを作成します。
	// 
	//=============================================================================
	fStatus = performNoiseSuppression(
		modelFileName,						//モデルファイル名
		testSoundFileName,					//音声ファイル名
		noiseSoundFile,						//重畳ノイズサウンドファイ名
		noiseSuperposedSoundFileName,		//生成されるノイズ重畳サウンドファイル名
		noiseSuppressedSoundFileName,		//生成されるモデルによってノイズサプレッションされたサウンドファイル名
		soundFrameLength,					//FFT長
		nInputFrames,						//入力フレーム数
		nOutputFrames,						//出力フレーム数
		soundReconstructionSignalFactor,	//音声信号係数
		soundReconstructionNoiseFactor,		//ノイズ重畳係数
		lowFreqCuttingIndex,				//低周波カットするスペクトルのインデックス値
		complexSpectrumScalingFactor,		//FFT後のスペクトルに乗算する係数
		signalCreatingFactor				//音声生成後に乗算するスケーリング値
	);
	if (fStatus == FALSE) {
		printf("creating signal files failed\n");
		return -5;
	}
	SAVE_LOG_WITHOUT_RETURN("completed\n");
	return 0;
}

