#include "STDTypeDefinition.h"

#ifndef SimpleRingBuffer_H
#define SimpleRingBuffer_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tagSimpleRingBuffer{
	uint32_t*	pTopBuffer;
	uint32_t*	pBottomBuffer;
	uint32_t*	pWritePosition;
	uint32_t*	pReadPosition;
	uint32_t	UnitSize;
	uint32_t	nTotalUnit;
	uint32_t	nOcupied;
} SimpleRingBuffer;

void	SimpleRingBuffer_construct(SimpleRingBuffer* This, uint32_t* pBuffer, uint32_t unitDataSizeIn32BitWord, uint32_t nTotalUnit);
void	SimpleRingBuffer_clear(SimpleRingBuffer* This);
void	SimpleRingBuffer_singleWrite(SimpleRingBuffer* This, uint32_t* pData);
void*	SimpleRingBuffer_getObjectRelative(SimpleRingBuffer* This,int32_t numberOfUnit);
void	SimpleRingBuffer_moveReadPointer(SimpleRingBuffer* This,int32_t numberOfUnit);

#ifdef __cplusplus
}
#endif

#endif
