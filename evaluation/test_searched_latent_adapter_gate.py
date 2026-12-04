"""Check identity-preservation checkpoint selection for searched-code adapters."""
from training.train_searched_latent_adapter import passes_preservation_gate


def main():
    base={'exact_text':45,'correct_tokens':3976}
    assert passes_preservation_gate({'exact_text':46,'correct_tokens':3976},base,base)
    assert passes_preservation_gate({'exact_text':45,'correct_tokens':3977},base,base)
    assert not passes_preservation_gate({'exact_text':46,'correct_tokens':3975},base,base)
    assert not passes_preservation_gate({'exact_text':44,'correct_tokens':4000},base,base)
    print('Searched-latent adapter preservation checks passed.')


if __name__=='__main__': main()
