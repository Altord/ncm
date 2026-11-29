"""Test chunking at Unicode boundaries and refusal of lossy tokenization."""
from evaluation.codec_roundtrip_chunks import split_text


def main():
    text=('class Ω {\r\n  string s = "🐍";\r\n}\r\n'*80)
    encode=lambda s: list(s)+['EOS']
    decode=lambda ids: ''.join(ids[:-1])
    parts=split_text(text,32,encode,decode)
    assert len(parts)>1 and ''.join(parts)==text
    assert all(len(encode(part))<=32 for part in parts)
    assert split_text('',32,encode,decode)==['']
    try:
        split_text('abc',32,encode,lambda ids:'bad')
        raise AssertionError('Lossy tokenizer accepted')
    except ValueError:
        pass
    print('Unicode-preserving codec chunk checks passed.')


if __name__=='__main__': main()
