"""Check promotion rules, including regression and provenance guards."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from training.data import sha256_file


def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); validation=root/'validation'; validation.write_text('validation')
        base=root/'base'; base.write_text('base')
        initial={'examples':54,'correct_tokens':1000,'valid_tokens':1100,'exact_text':19}
        def checkpoint(name,exact,correct,weight):
            path=root/(name+'.pt'); path.write_text(name)
            report={'initial':initial,'selected':{**initial,'exact_text':exact,'correct_tokens':correct},
                    'selected_step':1,'weight':weight,'validation_sha256':sha256_file(validation),
                    'base_sha256':sha256_file(base),'output_sha256':sha256_file(path)}
            path.with_suffix('.report.json').write_text(json.dumps(report))
            return path
        control=checkpoint('control',21,1001,0)
        improved=checkpoint('improved',23,1002,.1)
        regression=checkpoint('regression',30,999,.5)
        out=root/'selection.json'
        subprocess.run([sys.executable,'-m','evaluation.select_searched_encoder_candidate','--control',str(control),
                        '--candidate',str(improved),'--candidate',str(regression),'--validation',str(validation),
                        '--base-checkpoint',str(base),'--output',str(out)],check=True,capture_output=True)
        assert json.loads(out.read_text())['promoted']==str(improved)
        improved.write_text('tampered')
        result=subprocess.run([sys.executable,'-m','evaluation.select_searched_encoder_candidate','--control',str(control),
                               '--candidate',str(improved),'--validation',str(validation),'--base-checkpoint',str(base),
                               '--output',str(root/'invalid.json')],capture_output=True)
        assert result.returncode!=0 and not (root/'invalid.json').exists()
    print('Encoder candidate promotion checks passed.')


if __name__=='__main__': main()
