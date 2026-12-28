# SpaniSLM — Loop

Implementación base de **Looped Transformers** del equipo **Loop** de SpaniSLM, compatible 1:1 con el dataset, el tokenizador y la evaluación oficial de [Parámetro Golfo](https://github.com/SpaniSLM/parametro-golfo).

## Arquitectura (`src/model.py`)

Estructura estilo **Inkling** (`prelude → core × K → coda`, sin gating entre pasadas en esta primera versión):

```text
emb (tied) -> prelude (2L) -> core (3L compartidas × K=3) -> coda (1L) -> RMSNorm -> lm_head
```

* **Bloque moderno:** Pre-RMSNorm, QK-Norm, RoPE (`θ = 10.000`), SwiGLU (`mlp = 2048`) sin bias y soporte opcional de GQA (`--kv-heads`).
* **Loop puro por defecto (`--lora-rank 0`):** 55.1 M parámetros únicos (-43.6 % frente al baseline) y 12 capas ejecutadas por token (97.5 M parámetros ejecutados).
* **RRT LoRA opcional (`--lora-rank N`):** añade adaptadores LoRA + RMSNorms propios por iteración `k` (*Relaxed Recursive Transformers*, Bae et al., ICLR 2025).
* **Exportación exacta a Hugging Face:** `save_hf` desenrolla las `K` vueltas (fusionando LoRAs si aplica) a `Qwen3ForCausalLM` para evaluar directamente con `lm-eval`.

## Cómo ejecutar

Usa el mismo entorno que `parametro-golfo` (`torch`, `transformers>=4.57,<5`, `pyarrow`, `huggingface_hub`, `lm_eval[hf]==0.4.13`):

```bash
# Smoke test de equivalencia numérica y exportación HF
python tests/test_loop.py

# Minigolfo — Loop puro estilo Inkling (por defecto)
python src/train.py --etapa minigolfo --salida resultados/minigolfo_loop_puro

# Minigolfo — Con RRT LoRA opcional (r=16)
python src/train.py --etapa minigolfo --lora-rank 16 --salida resultados/minigolfo_loop_rrt16
```

`src/train.py` descarga y verifica por SHA-256 el tokenizador oficial `spanislm-16k-baseline` automáticamente y ajusta los pasos al presupuesto exacto de FLOPs.

## Resultados y log de experimentos

Todos los runs, curvas y próximos controles se registran en [EXPERIMENTS.md](EXPERIMENTS.md).

## Licencia y contribuciones

**El proyecto se distribuye bajo Apache-2.0. Al contribuir, aceptas el CLA: en la máxima medida permitida por la ley, cedes a SpaniSLM los derechos económicos sobre tu aportación para integrarla en el proyecto.**

Lee las condiciones antes de participar:

- [Licencia Apache-2.0](LICENSE)
- [Condiciones de contribución](CONTRIBUTING.md)
- [Contributor License Agreement (CLA)](CLA.md)

La participación es voluntaria y no remunerada, salvo acuerdo escrito. Los documentos no garantizan que nunca pueda existir una reclamación judicial; el CLA es una plantilla pendiente de revisión jurídica.
