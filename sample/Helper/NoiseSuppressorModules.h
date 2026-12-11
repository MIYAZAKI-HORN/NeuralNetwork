#ifndef NOISE_SUPPRESSOR_MODULES_H
#define NOISE_SUPPRESSOR_MODULES_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>
#include <stdlib.h>
#include "STDTypeDefinition.h"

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
	flt32_t		complexSpectrumScalingFactor	//FFT後のスペクトルに乗算する係数
);

//=====================================================================================
// モデルの学習を実行する
//=====================================================================================bool_t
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
	flt32_t		lammda_lmstftl					//LMSTFT損失係数	
);	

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
	flt32_t		signalCreatingFactor			//音声生成後に乗算するスケーリング値
);

#ifdef __cplusplus
}
#endif

#endif

