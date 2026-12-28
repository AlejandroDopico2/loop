# Log de Experimentos — SpaniSLM Loop

Registro vivo de runs del equipo **Loop** sobre el dataset y examen oficial de [Parámetro Golfo](https://github.com/SpaniSLM/parametro-golfo) (`spanislm_bpb_heldout` v1.2, `prefix_token_id=1`, `0.40 ES + 0.20 CA + 0.20 GL + 0.20 EU`).

> **Regla:** un cambio cada vez, respetando el presupuesto de FLOPs (`6 × parámetros_ejecutados × tokens`) y reportando siempre **BPB vs FLOPs** y **BPB vs parámetros totales**.

---

## Minigolfo (`~3 × 10¹⁷` FLOPs)

| Run | Arquitectura | Params únicos | Params ejecutados | 10 % | 25 % | 50 % | 75 % | **100 % (BPB ↓)** | Estado / Notas |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` *(ref)* | Denso `12L` (`LN+GELU`) | 97.6 M | 97.6 M | 1.8543 | 1.4128 | 1.2650 | 1.1976 | **1.1688** | Referencia oficial `parametro-golfo` |
| `loop-puro-k3` | `2+3×3+1` (`SwiGLU+QKNorm`, `r=0`) | 55.1 M | 97.5 M | — | — | — | — | — | *Pendiente (siguiente run de control)* |
| `loop-rrt16-v1` | `2+3×3+1` (`LN+GELU`, `r=16`) | 56.9 M | 99.4 M | 1.8641 | 1.4193 | 1.2899 | 1.2215 | 1.1943 | 1× RTX 5080, 1.32 h ([resumen](results/minigolfo_loop_rrt16_v1.json)) |
| **`loop-modern-rrt16-v2`** | `2+3×3+1` (`SwiGLU+QKNorm`, `r=16`) | **57.2 M (-41 %)** | 99.6 M | **1.7944** | **1.3929** | **1.2635** | 1.2044 | **1.1790** | 1× RTX 5080, 1.38 h ([resumen](results/minigolfo_loop_modern_rrt16_v2.json)) |

![Curva Minigolfo Baseline vs Loop RRT v1 y v2](docs/curva_minigolfo_v1_v2.png)

### Desglose por idioma (`ck_100`)

| Run | ES | CA | GL | EU | Ponderado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(97.6 M)* | 1.0491 | 1.1735 | 1.2297 | 1.3424 | **1.1688** |
| `loop-rrt16-v1` *(56.9 M)* | 1.0703 | 1.1990 | 1.2573 | 1.3744 | 1.1943 |
| `loop-modern-rrt16-v2` *(57.2 M)* | 1.0581 | 1.1817 | 1.2390 | 1.3581 | **1.1790** |

### Notas y próximos controles en cola
1. **`loop-puro-k3` (`--lora-rank 0`):** baseline de looping puro sin LoRA para aislar exactamente cuánto aporta RRT.
2. **Control iso-parámetros:** denso modernizado de ~57 M para medir la ganancia real del looping a igual memoria.
3. **Variantes:** `K=2` (`2+4×2+2`, ~71 M únicos), GQA + SwiGLU más ancho, gating entre pasadas (Inkling) e *input injection* (Huginn).
