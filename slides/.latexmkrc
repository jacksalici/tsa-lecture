# theme needs fontspec: build with LuaLaTeX
$pdf_mode = 4;
# pinned theme from the submodule, prepended so it wins over an installed copy
ensure_path('TEXINPUTS', './pulito//');
