from pathlib import Path
import re
import pypandoc
root=Path(__file__).resolve().parents[1]
source=(root/'main.tex').read_text(encoding='utf-8')
title=re.search(r'\\title\{(.*?)\}\s*\\author',source,re.S).group(1)
author='Author names to be added; affiliation to be added'
body=source.split('\\begin{document}',1)[1].rsplit('\\end{document}',1)[0]
for section in re.findall(r'\\input\{([^}]+)\}',body):
    path=root/(section+'.tex')
    body=body.replace(f'\\input{{{section}}}',path.read_text(encoding='utf-8'))
body=body.replace('\\begin{figure*}','\\begin{figure}').replace('\\end{figure*}','\\end{figure}')
pat=re.compile(r'\\begin\{algorithm\}(?:\[[^]]*\])?\s*\\caption\{(.*?)\}\\label\{[^}]*\}\s*\\begin\{algorithmic\}(?:\[[^]]*\])?(.*?)\\end\{algorithmic\}\s*\\end\{algorithm\}',re.S)
def algorithm(m):
    caption=m.group(1).strip(); code=m.group(2).strip()
    code=code.replace('\\Require','\\item \\textbf{Input:}').replace('\\Ensure','\\item \\textbf{Output:}')
    code=code.replace('\\State','\\item ').replace('\\If','\\item If').replace('\\Else','\\item Else').replace('\\EndIf','\\item End if')
    code=code.replace('\\For','\\item For').replace('\\EndFor','\\item End for').replace('\\Return','Return').replace('\\Comment','\\textit{Note:}')
    code=re.sub(r'\\label\{[^}]*\}','',code)
    code=re.sub(r'\\item\s*\\item',r'\\item',code)
    return f'\\subsubsection*{{Algorithm: {caption}}}\n\\begin{{enumerate}}\n{code}\n\\end{{enumerate}}'
body,n=pat.subn(algorithm,body)
text_macros={r'\DFMTNS':'PACE-Net with ROUTE and SATIE',r'\DFMTN':'PACE-Net with ROUTE',r'\CAMTNS':'PACE-Net',r'\CAMTN':'PACE-Net without SATIE',r'\MTN':'MTN',r'\ESAS':'encoder self-attention sharing'}
for macro,repl in text_macros.items(): body=body.replace(macro,repl)
for macro,repl in {r'\LN':r'\operatorname{LN}',r'\MHA':r'\operatorname{MHA}',r'\FFN':r'\operatorname{FFN}',r'\Drop':r'\operatorname{Drop}',r'\Emb':r'\operatorname{Emb}',r'\R':r'\mathbb{R}'}.items(): body=body.replace(macro,repl)
body=re.sub(r'\\verify\{[^}]*\}','',body)
body=body.replace('\\maketitle','').replace('\\bibliographystyle{plainnat}','').replace('\\bibliography{references}','')
body=re.sub(r'(\\includegraphics)(?:\[[^]]*\])?\{([^}]+)\}',lambda m: '\\includegraphics{'+re.sub(r'\.pdf$', '.png',m.group(2))+'}',body)
out='\\title{'+title+'}\n\\author{'+author+'}\n\\date{}\n\\begin{document}\n'+body+'\n\\end{document}\n'
work=root/'reports'/'word_source';work.mkdir(parents=True,exist_ok=True)
tex=work/'main_word.tex';tex.write_text(out,encoding='utf-8')
print('converted algorithms:',n,'source:',tex)


csl=work/'pace_numeric.csl'
docx=root/'PACE_NET_EDITABLE_MANUSCRIPT.docx'
pypandoc.convert_file(str(tex),to='docx',format='latex',outputfile=str(docx),extra_args=['--standalone','--citeproc',f'--bibliography={root / "references.bib"}',f'--csl={csl}',f'--resource-path={root};{root / "HIGH_RESOLUTION_FIGURES"}'])
print('Word manuscript:',docx,'bytes:',docx.stat().st_size)
