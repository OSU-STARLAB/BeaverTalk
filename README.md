# BeaverTalk: Oregon State University's IWSLT 2025 Simultaneous Speech Translation System
## Installation
Install the necessary dependencies by running the following command.
```
pip install -r requirements.txt
```
Install the SimulEval toolkit with the following commands.
```
git clone https://github.com/facebookresearch/SimulEval.git
cd SimulEval
pip install -e .
```
## Data Preparation
The filtering scripts for the en-de and en-zh language pairs of the OpenSubtitles dataset are provided in the `data_filter` folder.

The dataset for the en-de filtered Open Subtitles dataset: [en-de](https://huggingface.co/datasets/raffelm/iwslt25-filtered-mem)

The dataset for the en-zh filtered Open Subtitles dataset: [en-zh](https://huggingface.co/datasets/raffelm/opus-en-zh-filtered-mem-big2)
## Fine-Tuning
Provided below is an example fine-tuning script
```
python {REPO_ROOT_PATH}/finetune/finetune.py  \
--model  google/gemma-3-12b-it  \
--training-set  raffelm/iwslt25-filtered-mem  \
--validation-set  agostinvic/opensubtitles.2018.paired.en-de.dev_augmented  \
--source-lang  en  --target-lang  de  \
--lora-alpha  16  --lora-dropout  0.1  --lora-r  64  \
--use-4bit  --bnb-4bit-compute-dtype  bfloat16  --bnb-4bit-quant-type  nf4  --bnb  --peft  \
--bsz  4  --update-freq  16  \
--optim  paged_adamw_32bit  --lr  2e-4  --lr-scheduler  inverse_sqrt  --weight-decay  0.1  \
--warmup-ratio  0.03  --max-grad-norm  1  --save-strategy  epoch  --num-train-epochs  1 \
--evaluation-strategy  steps  --eval-interval  1000  --log-interval  1000 \
--max-seq-length  256  \
--output-dir ${OUTPUT_DIR}  \
```

## Inference
Provided below is an example evaluation script
```
simuleval  \
--agent ${REPO_ROOT_PATH}/inference/agents/agent_vad.py  \
--source-segment-size  100  \
--source ${REPO_ROOT_PATH}/src.txt  \
--target ${REPO_ROOT_PATH}/tgt.txt\
--step-length  $step_length  \
--whisper-model  large-v2  \
--translation-model  google/gemma-3-12b-it  \
--output  $output_dir  \
--device  cuda  \
--translation-language  de  \
--translation-la-policy  $translation_la_policy  \
--transcript-context  $transcript_context  \
--translation-max-num-chunk  $translation_max_num_chunk  \
--voice-threshold  $voice_threshold  \
--max-unvoiced-length  $max_unvoiced_length  \
--computation-aware  \
--adapter-path  ${ADAPTER_PATH}
```

## Citation
When employing or extending this code, please consider citing us as:

```
@inproceedings{raffel-etal-2025-beavertalk,
    title = "{B}eaver{T}alk: {O}regon State University{'}s {IWSLT} 2025 Simultaneous Speech Translation System",
    author = "Raffel, Matthew  and
      Agostinelli III, Victor  and
      Chen, Lizhong",
    editor = "Salesky, Elizabeth  and
      Federico, Marcello  and
      Anastasopoulos, Antonis",
    booktitle = "Proceedings of the 22nd International Conference on Spoken Language Translation ({IWSLT} 2025)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria (in-person and online)",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.iwslt-1.30/",
    doi = "10.18653/v1/2025.iwslt-1.30",
    pages = "301--308",
    ISBN = "979-8-89176-272-5",
    abstract = "This paper discusses the construction, fine-tuning, and deployment of BeaverTalk, a cascaded system for speech-to-text translation as part of the IWSLT 2025 simultaneous translation task. The system architecture employs a VAD segmenter for breaking a speech stream into segments, Whisper Large V2 for automatic speech recognition (ASR), and Gemma 3 12B for simultaneous translation. Regarding the simultaneous translation LLM, it is fine-tuned via low-rank adaptors (LoRAs) for a conversational prompting strategy that leverages a single prior-sentence memory bank from the source language as context. The cascaded system participated in the English-German and English-Chinese language directions for both the low and high latency regimes. In particular, on the English-German task, the system achieves a BLEU of 24.64 and 27.83 at a StreamLAAL of 1837.86 and 3343.73, respectively. Then, on the English-Chinese task, the system achieves a BLEU of 34.07 and 37.23 at a StreamLAAL of 2216.99 and 3521.35, respectively."
}
```
