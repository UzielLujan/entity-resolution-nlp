# Replica la configuración de LaTeX Workshop (VS Code) para compilar desde la terminal:
# todo lo generado va a out/, igual que al compilar desde el editor.
# Uso: ejecutar desde manuscript/ con `latexmk Tesis_UzielLujan.tex`.
$pdf_mode = 1;
$out_dir  = 'out';
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
