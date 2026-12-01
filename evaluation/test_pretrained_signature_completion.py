from evaluation.evaluate_pretrained_signature_completion import signature_and_suffix


def main():
    assert signature_and_suffix('Complete this C# method: int M()', 'int M() => 1;')==('int M()',' => 1;')
    assert signature_and_suffix('other', 'int M()') is None
    assert signature_and_suffix('Complete this C# method: int M()', 'int N()') is None
    print('Signature completion split checks passed.')


if __name__=='__main__': main()
