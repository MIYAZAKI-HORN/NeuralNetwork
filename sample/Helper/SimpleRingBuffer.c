#include "STDTypeDefinition.h"
#include "SimpleRingBuffer.h"

static
void
copyUnit(uint32_t* pDestination, uint32_t* pSource, uint32_t sizeIn32BitWord) {
	uint32_t*	pDest	= pDestination;
	uint32_t*	pSour	= pSource;
	uint32_t	size	= sizeIn32BitWord;
	while (size--) {
		*pDest++ = *pSour++;
	}
}

void		
SimpleRingBuffer_construct(SimpleRingBuffer* This, uint32_t* pBuffer, uint32_t unitSizeIn32BitWord, uint32_t nTotalUnit) {
	This->pTopBuffer			= pBuffer;
	This->pBottomBuffer			= pBuffer + unitSizeIn32BitWord * (nTotalUnit-1);
	This->UnitSize				= unitSizeIn32BitWord;
	This->nTotalUnit			= nTotalUnit;
	This->pWritePosition		= This->pTopBuffer;
	This->pReadPosition			= This->pTopBuffer;
	This->nOcupied				= 0;
	//初期化
	uint32_t*	pTemp	= pBuffer;
	uint32_t	sizeIn32Bit		= unitSizeIn32BitWord * nTotalUnit;
	while( sizeIn32Bit-- ) {
		*pTemp++ = 0;
	}
}

void 
SimpleRingBuffer_clear(SimpleRingBuffer* This) {
	This->pWritePosition	= This->pTopBuffer;
	This->pReadPosition		= This->pTopBuffer;
	This->nOcupied			= 0;
}

void* 
SimpleRingBuffer_getObjectRelative(SimpleRingBuffer* This,int32_t numberOfUnit) {
	uint32_t*	ptr;
	uint32_t	counter;
	ptr = This->pReadPosition;
	if( numberOfUnit > 0 ) {
		//前進
		counter = numberOfUnit;
		while( counter-- ) {
			if( ptr == This->pBottomBuffer){
				ptr = This->pTopBuffer;
			}else{
				ptr += This->UnitSize;
			}
		}
	} else {
		//後退
		counter = -numberOfUnit;
		while( counter-- ) {
			if( ptr == This->pTopBuffer){
				ptr = This->pBottomBuffer;
			}else{
				ptr -= This->UnitSize;
			}
		}
	}
	return ptr;
}

void 
SimpleRingBuffer_singleWrite(SimpleRingBuffer* This, uint32_t* pData) {
	//copy unit
	copyUnit(This->pWritePosition, pData, This->UnitSize);
	//move pointer
	This->pWritePosition += This->UnitSize;
	if(This->pWritePosition > This->pBottomBuffer){
		This->pWritePosition = This->pTopBuffer;
	}
	//update ocupied number
	if(This->nOcupied < (This->nTotalUnit-1)){
		This->nOcupied++;
	}
}

void
SimpleRingBuffer_moveReadPointer(SimpleRingBuffer* This,int32_t numberOfUnit) {
	int32_t	counter;
	if( numberOfUnit > 0 ) {
		//前進
		counter = numberOfUnit;
		while( counter-- ) {
			if(This->nOcupied > 0){
				if( This->pReadPosition == This->pBottomBuffer){
					This->pReadPosition = This->pTopBuffer;
				}else{
					This->pReadPosition += This->UnitSize;
				}
				This->nOcupied--;
			}
		}
	} else {
		//後退
		counter = -numberOfUnit;
		while( counter-- ) {
			if( This->pReadPosition == This->pTopBuffer){
				This->pReadPosition = This->pBottomBuffer;
			}else{
				This->pReadPosition -= This->UnitSize;
			}
			This->nOcupied += 1;
		}
	}
}
