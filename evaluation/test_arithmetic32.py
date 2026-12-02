"""Exercise adaptive arithmetic coding with varying alphabets and frequencies."""
import random
from evaluation.arithmetic32 import Decoder,Encoder


def main():
    rng=random.Random(13)
    for count in (1,2,17,1000):
        distributions=[]; symbols=[]; enc=Encoder()
        for _ in range(count):
            freq=[rng.randrange(1,1000) for _ in range(rng.randrange(2,50))]
            c=[0]
            for f in freq: c.append(c[-1]+f)
            symbol=rng.randrange(len(freq)); distributions.append(c); symbols.append(symbol); enc.encode(c,symbol)
        dec=Decoder(enc.finish()); assert [dec.decode(c) for c in distributions]==symbols
    print('Arithmetic coder round-trip checks passed.')


if __name__=='__main__': main()
