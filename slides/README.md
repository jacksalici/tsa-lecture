# Slides

Beamer source of the slides ([`tsa4iot.tex`](tsa4iot.tex)) for the course of "Internet of Things", using the [Pulito](https://github.com/jacksalici/PulitoBeamerTheme) Beamer theme, pinned as a git submodule in `pulito/`. The compiled PDF is [`tsa4iot.pdf`](tsa4iot.pdf).

## Build

Clone with the submodule (or run `git submodule update --init` in an existing clone), then build the PDF with LuaLaTeX (needs the `beamer`, `tcolorbox`, `inter`, `inconsolata` and `twemojis` packages):

```bash
git clone --recurse-submodules https://github.com/jacksalici/tsa-lectures.git
cd tsa-lectures/slides && latexmk tsa4iot.tex
```

Update the theme with `git submodule update --remote slides/pulito`.
