# Log de Experimentos — SpaniSLM Loop

Registro vivo de runs del equipo **Loop** sobre el dataset y examen oficial de [Parámetro Golfo](https://github.com/SpaniSLM/parametro-golfo) (`spanislm_bpb_heldout` v1.2, `prefix_token_id=1`, `0.40 ES + 0.20 CA + 0.20 GL + 0.20 EU`).

> **Regla:** un cambio cada vez, respetando el presupuesto de FLOPs (`6 × parámetros_ejecutados × tokens`) y reportando siempre **BPB vs FLOPs** y **BPB vs parámetros totales**.

---

## Minigolfo (`~3 × 10¹⁷` FLOPs, 1× RTX 5080)

| Run | Arquitectura | Params únicos | Capas ejec. | Tokens | 10 % | 25 % | 50 % | 75 % | **100 % (BPB ↓)** | Resumen |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(ref)* | Denso `12L` (`LN+GELU`, `K=1`) | 97.6 M | 12 L | 500 M | 1.8543 | 1.4128 | 1.2650 | 1.1976 | **1.1688** | `parametro-golfo` |
| **`loop-modern-rrt16`** | `2+3×3+1` (`SwiGLU+QKNorm`, `r=16`) | **57.2 M (-41 %)** | 12 L | 490 M | **1.7944** | **1.3929** | **1.2635** | 1.2044 | **1.1790** | [json](results/minigolfo_loop_modern_rrt16_v2.json) |
| **`loop-puro-55m`** | `2+3×3+1` (`LN+GELU`, `K=3, r=0`) | **55.1 M (-44 %)** | 12 L | 500 M | 1.8598 | 1.4205 | 1.2837 | 1.2198 | **1.1933** | [json](results/minigolfo_loop_puro_55m.json) |
| `loop-rrt16-v1` | `2+3×3+1` (`LN+GELU`, `K=3, r=16`) | 56.9 M (-42 %) | 12 L | 491 M | 1.8641 | 1.4193 | 1.2899 | 1.2215 | 1.1943 | [json](results/minigolfo_loop_rrt16_v1.json) |
| `loop-puro-97m-k2` | `3+6×2+3` (`LN+GELU`, `K=2, r=0`) | 97.6 M | 18 L | 348 M | 2.0816 | 1.5725 | 1.3324 | 1.2475 | 1.2175 | [json](results/minigolfo_loop_puro_97m_k2.json) |
| `loop-puro-97m-k3` | `3+6×3+3` (`LN+GELU`, `K=3, r=0`) | 97.6 M | 24 L | 267 M | 2.2272 | 1.7943 | 1.4113 | 1.3102 | 1.2702 | [json](results/minigolfo_loop_puro_97m_k3.json) |

![Curvas y frontera de Pareto Minigolfo](docs/curva_minigolfo_v1_v2.png)

### Desglose por idioma (`ck_100`)

| Run | ES | CA | GL | EU | **Ponderado** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(97.6 M)* | 1.0491 | 1.1735 | 1.2297 | 1.3424 | **1.1688** |
| `loop-modern-rrt16` *(57.2 M)* | 1.0581 | 1.1817 | 1.2390 | 1.3581 | **1.1790** |
| `loop-puro-55m` *(55.1 M)* | 1.0691 | 1.1988 | 1.2553 | 1.3743 | **1.1933** |
| `loop-rrt16-v1` *(56.9 M)* | 1.0703 | 1.1990 | 1.2573 | 1.3744 | 1.1943 |
| `loop-puro-97m-k2` *(97.6 M, 348 M tok)* | 1.0916 | 1.2218 | 1.2801 | 1.4022 | 1.2175 |
| `loop-puro-97m-k3` *(97.6 M, 267 M tok)* | 1.1379 | 1.2760 | 1.3352 | 1.4641 | 1.2702 |

---

## Conclusiones de esta primera ronda de ablaciones

1. **Barrido de `K` a 97.6 M únicos (`K = 1 → 2 → 3`) bajo FLOPs fijos:** `1.1688` → `1.2175` → `1.2702`. En régimen *compute-optimal* (Minigolfo), sacrificar tokens (500 M → 348 M → 267 M) para meter más capas ejecutadas degrada el BPB de forma monótona.
2. **El punto dulce de LOOP a FLOPs fijos es mantener 12 L ejecutadas (500 M tokens) y recortar parámetros únicos:** `loop-puro-55m` (`1.1933`) supera ampliamente a `97.6 M K=2` (`1.2175`) y `K=3` (`1.2702`) con un 44 % menos de parámetros.
3. **Loop puro (`r=0`) vs. RRT (`r=16`) a iguales FLOPs:** empate técnico (`1.1933` vs `1.1943`), con ligera ventaja de Loop puro por ver 9 M tokens más y +15 % de throughput (`118.6k` vs `103.2k` tok/s).
4. **Modernizar el bloque (`SwiGLU + RMSNorm + QK-Norm`)** recorta `-0.0153` BPB (`1.1943 → 1.1790`), ganando al baseline denso de 97.6 M hasta el 50 % y terminando a solo `+0.0102` BPB con un 41 % menos de parámetros.

## Próximos controles propuestos
- Control iso-parámetros: denso modernizado de ~55–57 M para medir la ganancia neta del looping a igual memoria.
- *Layer-by-layer loop* (`1,1,1 → 2,2,2 → 3,3,3`) vs. *block loop* (`1,2,3 → 1,2,3 → 1,2,3`).
- Gating entre pasadas (Inkling) e *input injection* (Huginn) + entrenamiento con `K` variable.
- Router de profundidad por token (*Mixture-of-Recursions / MoR*).
