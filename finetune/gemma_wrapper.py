from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM, Gemma3ForCausalLM
from peft import LoraConfig
from trl import SFTTrainer
from argparse import ArgumentParser, Namespace
from trainer_wrapper import LLMSimulSFTTrainerWrapper
from conv_data_collator import DataCollatorForCompletionOnlyConvLM
import os
import random
import torch
from collections import defaultdict
from simalign import SentenceAligner
from functools import partial

'''
The below class serves as a wrapper for fine-tuning Falcon for simultaneous translation
via SFTTrainer. This extends from LLMSimulSFTTrainerWrapper and implements remaining 
unimplemented behavior from the parent wrapper.
'''

class GemmaSFTTrainerWrapper(LLMSimulSFTTrainerWrapper):
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.resume_from_checkpoint = args.resume_from_checkpoint
    
    @classmethod
    def add_args(cls, parser: ArgumentParser):
        super().add_args(parser)
        parser.add_argument("--resume-from-checkpoint", action="store_true")

        #Converstational Prompt Arguments
        parser.add_argument("--delta-min", type=int, default=2)
        parser.add_argument("--delta-max", type=int, default=10)
        parser.add_argument("--beta", type=float, default=0.5)
        parser.add_argument("--rho-min", type=float, default=0.5)
        parser.add_argument("--rho-max", type=int, default=0.9)

    def setup_peft_config(self, args):
            
        self.peft_config = LoraConfig(
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "up_proj",
                "down_proj",
                "gate_proj",
            ],
            modules_to_save=["word_embeddings", "lm_head"],
        )
    
    def setup_model_and_tokenizer(self, args):
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remove_code=True,
        )
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.tokenizer.add_special_tokens({'additional_special_tokens': ['<src>', '</src>', '<tgt>', '</tgt>']})
        
        #English to German
        if 'gemma-3' in self.model_name:
            self.model = Gemma3ForCausalLM.from_pretrained(
                self.model_name,
                quantization_config= self.bnb_config if self.bnb else None,
                device_map="auto",
                torch_dtype="auto",
                trust_remote_code=True,
                attn_implementation="eager",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config= self.bnb_config if self.bnb else None,
                device_map="auto",
                torch_dtype="auto",
                trust_remote_code=True,
                attn_implementation="eager",
            )
        self.model.resize_token_embeddings(len(self.tokenizer))
 
 
    '''
    The direct SFTTrainer setup is relatively straightforward, but it's worth mentioning
    why the data collator is included. Without it, the entire input is assumed to be 
    what the model should attempt to predict. By providing the response template, the 
    collator will ensure that the model ignores all previous indices for the query during
    self-attention. This should result in some throughput increases.
    '''

    def setup_trainer(self, args):
        self.load_dataset()

        response_template = ["</tgt>", "</src>"]
        collator = DataCollatorForCompletionOnlyConvLM(response_template, tokenizer=self.tokenizer)

        if self.adapter_path is not None:
            self.model.load_adapter(args.adapter_path)
        
        self.myaligner = SentenceAligner(model="xlmr", token_type="bpe", matching_methods="i", device="cuda")

        self.delta_min = args.delta_min
        self.delta_max = args.delta_max
        self.beta = args.beta
        self.rho_min = args.rho_min
        self.rho_max = args.rho_max

        formatting = partial(format_func_mem, source_id=self.source, target_id = self.target, source_lang=self.source_lang, target_lang=self.target_lang, aligner=self.myaligner, delta_min=self.delta_min, delta_max=self.delta_max, beta=self.beta, rho_min=self.rho_min, rho_max=self.rho_max) 

        self.trainer = SFTTrainer(
            model=self.model,
            train_dataset=self.training,
            processing_class=self.tokenizer,
            eval_dataset=self.validation,
            peft_config=self.peft_config if self.peft else None,
            data_collator=collator,
            formatting_func=formatting,
            args=self.training_arguments,
        )
        compute_dtype = getattr(torch, args.bnb_4bit_compute_dtype)
        self.trainer.model.dtype = compute_dtype
        print("Trainer setup complete")

    def train(self):
        self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
    
    def evaluate(self):
        self.trainer.train(resume_from_checkpoint=False)

'''
Formatting function takes care of prompt specification for a given LLM and allows the data
collator to handle our data better. Example sentence at start of wait-3 translation:

    <human>: Given the English sentence {I'll tell you}, and the current translation in Spanish {},
    what's the next translated word? <assistant>: {Les}

'''

def generate_sequence(source, target, alignment, delta_min=2, delta_max=10, beta=0.5, rho_min=0.5, rho_max=0.9):
    # alignment first element is target, second element is source
    dict_align = defaultdict(list)
    set_align = set()
    # Keys are target words, values are source words
    # Creates a dependency graph for the target tokens
    for i, (k, v) in enumerate(tuple(alignment)):
        if len(alignment) > i+1 and k == alignment[i+1][0]:
            continue
        set_tmp = set(range(v+1)) - set_align
        dict_align[k] = sorted(list(set_tmp))
        set_align = set_align | set_tmp

    #Handles case where some targets have no dependencies
    for i in range(len(target)):
        #Enforces that the first read is a source token
        if i not in dict_align and i < min(dict_align):
            #print("Target case hit 1")
            tmp_list = dict_align[min(dict_align)]
            dict_align[min(dict_align)] = []
            dict_align[i] = tmp_list
        elif i not in dict_align:
            #print("Target case hit 2")
            dict_align[i] = []
    
    dict_align = dict(sorted(dict_align.items()))

    #Handles the case where the last source token does not align with any target token
    last_target_loc = alignment[-1][0]
    max_source = max(align[1] for align in alignment)
    if max_source < len(source)-1:
        #print("source hit")
        dict_align[last_target_loc] += list(range(max_source+1, len(source)))


    # Creates an alternating pattern using dependency graph
    dec_dict = defaultdict(list)
    i=0
    for k in dict_align:  
        if dict_align[k] != []:
            i+=1
            dec_dict[i] = [source[v] for v in dict_align[k]]
            i+=1
            dec_dict[i].append(target[k])
        else:
            dec_dict[i].append(target[k])
    

    # Merge pattern
    dec_dict_idx, merge_dict_idx = 1, 1
    merge_dict = defaultdict(list)
    while len(dec_dict) > dec_dict_idx:
        delta = min(2*random.randint(delta_min,delta_max), len(dec_dict)-dec_dict_idx)
        tmp_read_list = []
        tmp_write_list = []
        for i in range(dec_dict_idx, dec_dict_idx+delta, 2):
            tmp_read_list += dec_dict[i]
            tmp_write_list += dec_dict[i+1]
        merge_dict[merge_dict_idx] = tmp_read_list
        merge_dict[merge_dict_idx+1] = tmp_write_list
        merge_dict_idx += 2
        dec_dict_idx += delta
            
            
    # Shared prefix
    tmp_merge_dict = merge_dict.copy()
    for i in range(2, len(merge_dict), 2):
        shift_prop = random.uniform(rho_min, rho_max)
        beta = 1 if random.random() < beta else 0
        if beta:
            merge_dict[i+2] = tmp_merge_dict[i][int(shift_prop*len(merge_dict[i])):] + merge_dict[i+2]
            shift_len = len(tmp_merge_dict[i][int(shift_prop*len(merge_dict[i])):])
            if shift_len > 0:
                merge_dict[i] = merge_dict[i][:-shift_len]
            
    sequence = ''
    for i in range(1, len(merge_dict)+1):
        if i % 2 != 0:
            sequence += '<src><tgt> '
            sequence += ' '.join(merge_dict[i])
            sequence += '</tgt> '
        else:
            sequence += ' '.join(merge_dict[i])
            if i == len(merge_dict):
                sequence += '<eos>'
            sequence += '</src>'

    return sequence

        
        
def format_func(example, source_id, target_id, source_lang, target_lang, aligner, delta_min=2, delta_max=10, beta=0.5, rho_min=0.5, rho_max=0.9):
    output_texts = []  
    if not isinstance(example[source_id], list) or not isinstance(example[target_id], list):
        example[source_id] = [example[source_id]]
        example[target_id] = [example[target_id]]

    for src, tgt in zip(example[source_id], example[target_id]):
        source = src.split()
        target = tgt.split()
        alignments = aligner.get_word_aligns(target, source)['itermax']
        sequence_text = generate_sequence(source, target, alignments, delta_min=delta_min, delta_max=delta_max, beta=beta, rho_min=rho_min, rho_max=rho_max)
        text = f"<start_of_turn>user\nTranslate the following sentence from {source_lang} to {target_lang}<end_of_turn>\n<start_of_turn>model\n {sequence_text}"
        output_texts.append(text)

    return output_texts 

def format_func_mem(example, source_id, target_id, source_lang, target_lang, aligner, delta_min=2, delta_max=10, beta=0.5, rho_min=0.5, rho_max=0.9):
    output_texts = []  
    if not isinstance(example[source_id], list) or not isinstance(example[target_id], list) or not isinstance(example['mem_bank'], list):
        example[source_id] = [example[source_id]]
        example[target_id] = [example[target_id]]
        example['mem_bank'] = [example['mem_bank']]

    for src, tgt, mem_bank in zip(example[source_id], example[target_id], example['mem_bank']):
        source = src.split()
        target = tgt.split()
        source = ['<unk>'] if source == [] else source
        target = ['<unk>'] if target == [] else target
        alignments = aligner.get_word_aligns(target, source)['itermax']
        sequence_text = generate_sequence(source, target, alignments, delta_min=delta_min, delta_max=delta_max, beta=beta, rho_min=rho_min, rho_max=rho_max)
        if random.random() < 0.025:
            mem_bank = "<unk>"

        text = f"<start_of_turn>user\nUse the following sentence as context: {mem_bank} Now translate the following sentence from {source_lang} to {target_lang}<end_of_turn>\n<start_of_turn>model\n {sequence_text}"
        output_texts.append(text)

    return output_texts 