import re, nbformat as nbf
src=open("nb_source.py").read(); cells=[]
for blk in re.split(r"^# %%", src, flags=re.M)[1:]:
    first,_,body=blk.partition("\n")
    if first.strip().startswith("[markdown]"):
        cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().split("\n"))))
    else: cells.append(nbf.v4.new_code_cell(body.strip()))
nb=nbf.v4.new_notebook(); nb.cells=cells; nb.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}
nbf.write(nb,"Week3_Customer_Analysis.ipynb")
