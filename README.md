# SpaniSLM — Loop

Implementación base de **Looped Transformers** del equipo **Loop** de SpaniSLM, compatible 1:1 con el dataset (`rubenfb23/parametro-golfo-train`), el tokenizador (`spanislm-16k-baseline`), el presupuesto de FLOPs y la evaluación oficial (`spanislm_bpb_heldout` v1.2) de [Parámetro Golfo](https://github.com/SpaniSLM/parametro-golfo).

## Arquitectura (`src/model.py`)

Estructura estilo **Inkling** (`prelude → core × K → coda`) con bloque moderno (`RMSNorm` + `QK-Norm` + `RoPE` + `SwiGLU` sin bias + soporte GQA), **Loop puro por defecto (`--lora-rank 0`)**, **RRT LoRA opcional (`--lora-rank N`)**, orden `--loop-order {block,layer}` y soporte de optimizador `--opt {adamw,muon}`. Exporta desenrollado exactamente a `Qwen3ForCausalLM` para `lm-eval`.

## Cómo ejecutar

```bash
# Smoke test de equivalencia numérica y exportación HF
python tests/test_loop.py

# Minigolfo — Loop Modern K=2 (69.2M, -29% params) con Muon (mejor run actual: 1.1142 BPB)
python src/train.py --etapa minigolfo --prelude 2 --core 4 --coda 2 --loops 2 \
  --lora-rank 0 --opt muon --muon-lr 2e-3 --lr 1e-3 --salida resultados/loop_k2_muon

# Minigolfo — Loop puro K=3 (55.1M) con AdamW
python src/train.py --etapa minigolfo --salida resultados/loop_puro
```

---

## Log de Experimentos (Minigolfo, `~3 × 10¹⁷` FLOPs, 1× RTX 5080)

![Curvas Minigolfo — Todos los checkpoints](docs/curvas_minigolfo.png)

> Resumen de 1 línea por experimento (ordenados de mejor a peor BPB ponderado final `ck_100` en `spanislm_bpb_heldout` v1.2; todos en 1× RTX 5080, ~10 GB VRAM, ~1.2 h/run):

- **`1.1142`** *(ES 0.9991)* — **Loop Modern `K=2` + Muon** (`2+4×2+2 = 12L`, 69.2 M, `-29 %` params, 500 M toks, `muon_lr=2e-3`): **baja de `1.00` en ES y mejora `-0.0546` BPB al baseline** (gana desde el 10 %: `1.5277`).
- **`1.1641`** — **Loop Modern `K=2` + AdamW** (`2+4×2+2 = 12L`, 69.2 M, `-29 %` params, 500 M toks): **bate al baseline oficial (`1.1688`) en los 4 idiomas y en los 5 checkpoints** usando el mismo optimizador.
- **`1.1688`** — **Baseline Denso oficial** (`12L`, `LN+GELU`, 97.6 M, 500 M toks, AdamW `6e-4`): referencia de `parametro-golfo`.
- **`1.1790`** — **Loop Modern RRT `r=16`** (`2+3×3+1 = 12L`, 57.2 M, `-41 %` params, 490 M toks, AdamW): gana al baseline hasta el 50 % y acaba a solo `+0.0102` con 40 M params menos.
- **`1.1808`** — **Loop Modern puro `r=0`** (`2+3×3+1 = 12L`, 55.1 M, `-44 %` params, 500 M toks, AdamW): casi empata a RRT (`+0.0018`) sin adaptadores LoRA.
- **`1.1933`** — **Loop puro `block` 55 M** (`2+3×3+1 = 12L`, `LN+GELU`, 55.1 M, 500 M toks, AdamW): **gana `-0.0144` BPB al control denso del mismo tamaño (`1.2077`)**; demuestra que el looping funciona a igual memoria.
- **`1.1943`** — **Loop RRT `r=16` 57 M** (`2+3×3+1 = 12L`, `LN+GELU`, 56.9 M, 491 M toks, AdamW): empate técnico con Loop puro `r=0` en `LN+GELU` a igualdad de FLOPs.
- **`1.2063`** — **Loop `layer-by-layer` (`111→222→333`)** (`2+3×3+1 = 12L`, `LN+GELU`, 55.1 M, 500 M toks, AdamW): **`+0.0130` peor que *block loop*** y casi igual que el 6 L sin loop (`1.2077`); repetir capa a capa no compensa.
- **`1.2077`** — **Control Denso 6 L** (`6L`, `LN+GELU`, 55.1 M, 500 M toks, AdamW): referencia iso-parámetros sin looping.
- **`1.2175`** — **Loop puro `97.6 M K=2`** (`3+6×2+3 = 18L`, `LN+GELU`, 97.6 M, 348 M toks, AdamW): sacrificar tokens para añadir loops a 97.6 M empeora frente a mantener 500 M toks en 55 M (`1.1933`).
- **`1.2702`** — **Loop puro `97.6 M K=3`** (`3+6×3+3 = 24L`, `LN+GELU`, 97.6 M, 267 M toks, AdamW): confirma degradación monótona al recortar tokens en régimen *compute-optimal*.

## Licencia y contribuciones

**El proyecto se distribuye bajo Apache-2.0. Al contribuir, aceptas el CLA: en la máxima medida permitida por la ley, cedes a SpaniSLM los derechos económicos sobre tu aportación para integrarla en el proyecto.**

Lee las condiciones antes de participar:

- [Licencia Apache-2.0](LICENSE)
- [Condiciones de contribución](CONTRIBUTING.md)
- [Contributor License Agreement (CLA)](CLA.md)

La participación es voluntaria y no remunerada, salvo acuerdo escrito. Los documentos no garantizan que nunca pueda existir una reclamación judicial; el CLA es una plantilla pendiente de revisión jurídica.
