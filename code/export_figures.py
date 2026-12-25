"""Produce one vector PDF per figure. Compile the figures with report fonts."""
from pathlib import Path
import tempfile,subprocess,fitz
root=Path(__file__).resolve().parents[1]
d=root/'figures'
def export():
    appendix=(root/'code'/'plot_style.tex').read_text()
    paths=sorted(d.glob('fig*.tikz'))
    header=r'''\documentclass{article}
\usepackage[active,tightpage]{preview}
\setlength\PreviewBorder{4pt}
'''
    tex=header+appendix+r'''
\PreviewEnvironment{tikzpicture}
\begin{document}
'''+ '\n'.join(path.read_text() for path in paths)+r'\end{document}'
    with tempfile.TemporaryDirectory() as wd:
        file=Path(wd)/'charts.tex'
        file.write_text(tex)
        run=subprocess.run(['xelatex','-halt-on-error','-interaction=nonstopmode',file.name],cwd=wd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if run.returncode:
            print(run.stdout.decode(errors='ignore')[-1500:])
            run.check_returncode()
        pdf=fitz.open(file.with_suffix('.pdf'))
        assert len(pdf)==len(paths)
        for i,path in enumerate(paths):
            with fitz.open() as out:
                out.insert_pdf(pdf,from_page=i,to_page=i)
                assert out[0].get_text().strip() and out[0].get_drawings()
                out.save(path.with_suffix('.pdf'),garbage=4,deflate=True)
                print(path.stem,out[0].rect)
if __name__=='__main__':export()
