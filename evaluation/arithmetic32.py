"""Small integer arithmetic coder for bounded positive-frequency alphabets."""
from bisect import bisect_right

MASK=(1<<32)-1
HALF=1<<31
QUARTER=1<<30
THREE_QUARTER=3<<30


class BitWriter:
    def __init__(self): self.buffer=0; self.bits=0; self.data=bytearray()
    def write(self,bit):
        self.buffer=(self.buffer<<1)|bit; self.bits+=1
        if self.bits==8: self.data.append(self.buffer); self.buffer=0; self.bits=0
    def finish(self):
        if self.bits: self.data.append(self.buffer<<(8-self.bits)); self.buffer=0; self.bits=0
        return bytes(self.data)


class BitReader:
    def __init__(self,data): self.data=data; self.position=0
    def read(self):
        if self.position>=len(self.data)*8: return 0
        result=(self.data[self.position//8]>>(7-self.position%8))&1
        self.position+=1
        return result


class Encoder:
    def __init__(self): self.low=0; self.high=MASK; self.pending=0; self.writer=BitWriter()
    def _emit(self,bit):
        self.writer.write(bit)
        while self.pending: self.writer.write(1-bit); self.pending-=1
    def encode(self,cumulative,symbol):
        total=int(cumulative[-1]); a=int(cumulative[symbol]); b=int(cumulative[symbol+1])
        if not 0<=a<b<=total or total>QUARTER: raise ValueError('Invalid cumulative frequencies')
        span=self.high-self.low+1
        self.high=self.low+(span*b//total)-1; self.low=self.low+(span*a//total)
        while True:
            if self.high<HALF: self._emit(0)
            elif self.low>=HALF: self._emit(1); self.low-=HALF; self.high-=HALF
            elif self.low>=QUARTER and self.high<THREE_QUARTER:
                self.pending+=1; self.low-=QUARTER; self.high-=QUARTER
            else: break
            self.low=(self.low<<1)&MASK; self.high=((self.high<<1)|1)&MASK
    def finish(self):
        self.pending+=1; self._emit(0 if self.low<QUARTER else 1)
        return self.writer.finish()


class Decoder:
    def __init__(self,data):
        self.low=0; self.high=MASK; self.reader=BitReader(data); self.value=0
        for _ in range(32): self.value=((self.value<<1)|self.reader.read())&MASK
    def decode(self,cumulative):
        total=int(cumulative[-1]); span=self.high-self.low+1
        if total<1 or total>QUARTER: raise ValueError('Invalid total')
        scaled=((self.value-self.low+1)*total-1)//span
        symbol=bisect_right(cumulative,scaled)-1
        if not 0<=symbol<len(cumulative)-1: raise ValueError('Invalid arithmetic symbol')
        a=int(cumulative[symbol]); b=int(cumulative[symbol+1])
        if not a<b: raise ValueError('Zero frequency')
        self.high=self.low+(span*b//total)-1; self.low=self.low+(span*a//total)
        while True:
            if self.high<HALF: pass
            elif self.low>=HALF: self.low-=HALF; self.high-=HALF; self.value-=HALF
            elif self.low>=QUARTER and self.high<THREE_QUARTER:
                self.low-=QUARTER; self.high-=QUARTER; self.value-=QUARTER
            else: break
            self.low=(self.low<<1)&MASK; self.high=((self.high<<1)|1)&MASK
            self.value=((self.value<<1)|self.reader.read())&MASK
        return symbol
