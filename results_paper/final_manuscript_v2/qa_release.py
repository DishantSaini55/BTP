from pathlib import Path
import csv,hashlib,zipfile,re,sys,fitz
root=Path.cwd();out=root/'results_paper/final_manuscript_v2';old=root/'results_paper/final_manuscript_v1';fail=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
texfiles=[out/'main.tex',*sorted((out/'sections').glob('*.tex'))]
texts='\n'.join(p.read_text(encoding='utf-8-sig',errors='replace') for p in texfiles)
for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',texts):
 if not (out/name).is_file():fail.append('missing figure '+name)
cites=set()
for body in re.findall(r'\\cite\w*\{([^}]*)\}',texts): cites.update(k.strip() for k in body.split(','))
bib=(out/'references.bib').read_text(encoding='utf-8-sig',errors='replace'); bkeys=set(re.findall(r'@\w+\s*\{\s*([^,]+),',bib))
if cites-bkeys:fail.append('missing bibliography keys '+repr(sorted(cites-bkeys)))
if texts.count('figures/parameter_accuracy.png')!=1:fail.append('parameter-accuracy figure count is not one')
source_names=['OFFICIAL_TEST_SEED_RESULTS.csv','OFFICIAL_TEST_PER_VIDEO.csv','OFFICIAL_TEST_PER_TRACK.csv','OFFICIAL_TEST_PER_WINDOW.csv','OFFICIAL_TEST_MACRO_RESULTS.csv','OFFICIAL_TEST_PAIRED_COMPARISONS_v3.csv','OFFICIAL_TEST_TRACK_BOOTSTRAP_v3.csv','OFFICIAL_TEST_MODEL_SUMMARY_v3.csv','VIDEO_INDEX_KEY.csv']
for n in source_names:
 a=old/'supporting_data'/n;b=out/'supporting_data'/n
 if not a.is_file() or not b.is_file() or sha(a)!=sha(b):fail.append('support CSV mismatch '+n)
with zipfile.ZipFile(out/'OVERLEAF_SOURCE_v2.zip') as z:
 names=set(z.namelist())
 required=['main.tex','references.bib','sections/introduction.tex','sections/related_work.tex','sections/proposed_methodology.tex','sections/experimental_results.tex','sections/ablation_study.tex','sections/limitations_and_next_steps.tex','figures/per_video_mse.png','diagrams/cv_anchored_transformer.svg','supporting_data/VIDEO_INDEX_KEY.csv']
 for n in required:
  if n not in names:fail.append('ZIP missing '+n)
 for n in ['main.tex','references.bib','sections/proposed_methodology.tex']:
  if hashlib.sha256(z.read(n)).hexdigest()!=sha(out/n):fail.append('ZIP source mismatch '+n)
doc=fitz.open(out/'FINAL_RESEARCH_PAPER.pdf'); log=(out/'compile_pass6.log').read_bytes().decode('utf-8',errors='replace').replace('\x00','')
if len(doc)!=7:fail.append(f'expected 7 pages, got {len(doc)}')
if 'undefined citations' in log or 'undefined references' in log or 'Overfull \\hbox' in log:fail.append('final compile warning gate failed')
print('status','FAIL' if fail else 'PASS','pages',len(doc),'citation_keys',len(cites),'included_figures',len(re.findall(r'\\includegraphics',texts)))
print('overfull_count',len(re.findall(r'Overfull \\hbox',log)))
print('pdf_bytes',(out/'FINAL_RESEARCH_PAPER.pdf').stat().st_size,'zip_bytes',(out/'OVERLEAF_SOURCE_v2.zip').stat().st_size)
for x in fail:print('FAIL',x)
if fail:sys.exit(1)
