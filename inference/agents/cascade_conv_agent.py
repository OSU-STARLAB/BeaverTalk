import logging
from typing import Optional
from inference.speech_segmentation.speech_segmenter import SpeechSegmenter, TranslateAction
from simuleval.agents.states import AgentStates
from simuleval.agents import SpeechToTextAgent
from simuleval.agents.actions import WriteAction, ReadAction

from faster_whisper import WhisperModel
from transformers import Gemma3ForCausalLM, AutoTokenizer, AutoModelForCausalLM

from inference.agents.gemma_stopping_criteria import ConvStopTokenCriteria

import numpy as np
import spacy
import stanza

from peft import PeftModelForCausalLM

import torch

class CascadeConvAgent(SpeechToTextAgent):

    def __init__(self, args, segmenter : SpeechSegmenter):
        super().__init__(args)
        # set max thread to 1 to avoid deadlock
        torch.set_num_threads(1)
        assert segmenter is not None, "segmenter must be provided"
        self.device = args.device
        self.segmenter = segmenter
        self.segment_counter = 0
        self.step_length = args.step_length
        self.whisper_model = WhisperModel(
            model_size_or_path=args.whisper_model,
            device=self.device,
            compute_type="float16",
        )

        self.whisper_language = args.whisper_language
        self.translation_la_policy = args.translation_la_policy
        self.transcript_context = args.transcript_context
        self.translation_max_num_chunk= args.translation_max_num_chunk

        self.translation_tokenizer = AutoTokenizer.from_pretrained(args.translation_model)
        self.translation_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.translation_tokenizer.add_special_tokens({'additional_special_tokens': ['<src>', '</src>', '<tgt>', '</tgt>']})
        self.translation_tokenizer.src_lang = self.whisper_language
        self.translation_tokenizer.tgt_lang = args.translation_language
        if self.whisper_language == "en":
            self.source_lang = "English"
            #spacy.cli.download("en_core_web_sm")
            self.sentence_splitter = spacy.load("en_core_web_sm")
        elif self.whisper_language == "cs":
            self.source_lang = "Czech"
            stanza.download('cs')
            self.sentence_splitter = stanza.Pipeline('cs')
        
        if args.translation_language == "cs":
            self.target_lang = "Czech"
        elif args.translation_language == 'en':
            self.target_lang = "English"
        elif args.translation_language == "de":
            self.target_lang = "German"
        elif args.translation_language == "zh":
            self.target_lang = "Chinese"
        elif args.translation_language == "ja":
            self.target_lang = "Japanese"
        if 'gemma-3' in args.translation_model:
            self.translation_model = Gemma3ForCausalLM.from_pretrained(args.translation_model).to(self.device).eval()
        else:
            self.translation_model = AutoModelForCausalLM.from_pretrained(args.translation_model).to(self.device).eval()
        self.translation_model.resize_token_embeddings(len(self.translation_tokenizer))

        if args.adapter_path is not None:
            self.translation_model = PeftModelForCausalLM.from_pretrained(
                self.translation_model,
                args.adapter_path,
            )
            self.translation_model = self.translation_model.merge_and_unload()

        print("Stop")

    @staticmethod
    def add_args(parser):
        """
        Add arguments to the parser
        """
        parser.add_argument(
            "--step-length",
            type=float,
            default=1.0,
        )
        parser.add_argument(
            "--whisper-model",
            choices=["small", "medium", "large", "large-v2", "large-v3", "large-v3-turbo"],
            default="large-v3-turbo",
        )
        parser.add_argument(
            "--whisper-task",
            choices=["transcribe", "translate"],
            default="transcribe",
        )
        parser.add_argument(
            "--whisper-language",
            type=str,
            default="en",
        )
        parser.add_argument(
            "--device",
            type=str,
            default="cpu",
        )
        parser.add_argument(
            "--translation-model",
            type=str,
            default="google/gemma-3-1b-it",
        )
        parser.add_argument(
            "--adapter-path",
            type=str,
            default=None,
            help="Path to the adapter model",
        )
        parser.add_argument(
            "--translation-language",
            type=str,
            default="cs",
        )
        parser.add_argument(
            "--translation-la-policy",
            type=int,
            default=2,
            help="Translate every N tokens",
        )
        parser.add_argument(
            "--transcript-context",
            type=int,
            default=3,
            help="Number of previous words to keep in the transcript",
        )
        parser.add_argument(
            "--translation-max-num-chunk",
            type=int,
            default=20,
            help="Maximum chunks to translate",
        )


    def _ensure_state_attributes(self, states: AgentStates, reset: bool = False):
        if not hasattr(states, "last_transcribed") or reset:
            states.last_transcribed = 0
        if not hasattr(states, "stable_transcript") or reset:
            states.stable_transcript = []
        if not hasattr(states, "transcript_hypothesis") or reset:
            states.transcript_hypothesis = []
        if not hasattr(states, "previous_segment_transcript") or reset:
            states.previous_segment_transcript = []
        if not hasattr(states, "src_sentence_bank") or not hasattr(states, "tgt_pred_bank") or not hasattr(states, "src_group_lens") or reset:
            states.src_sentence_bank = [[]]
            states.src_group_lens = []
            states.tgt_pred_bank = []
        if not hasattr(states, "previous_sentence") or reset:
            states.previous_sentence = "<unk>"

    def _reset_state_for_asr_segment(self, states: AgentStates):
        states.last_transcribed = 0
        states.previous_segment_transcript = getattr(states, "stable_transcript", [])[-self.transcript_context:] if self.transcript_context > 0 else []
        states.stable_transcript = []
        states.transcript_hypothesis = []

    def _transcribe(self, states: AgentStates, segmenter_action: TranslateAction):
        speech_to_translate = segmenter_action.speech_to_translate()
        if len(speech_to_translate) == 0:
            return []
        speech_to_translate = np.array(speech_to_translate)
        segments, _ = self.whisper_model.transcribe(
            speech_to_translate,
            language=self.whisper_language,
            without_timestamps=True,
            prefix=" ".join(states.stable_transcript),
            initial_prompt=" ".join(states.previous_segment_transcript),
        )
        decoded_output = " ".join([segment.text.replace("...", "") for segment in segments]).split()
        stable_len = len(states.stable_transcript)
        if not segmenter_action.segment_finished:
            for prev_token, curr_token in zip(states.transcript_hypothesis[stable_len:], decoded_output[stable_len:-1]):
                if prev_token != curr_token:
                    break
                stable_len += 1
        else:
            stable_len = len(decoded_output)
        new_transcription = decoded_output[len(states.stable_transcript):stable_len]
        states.stable_transcript = decoded_output[:stable_len]
        states.last_transcribed = segmenter_action.segment_length()
        states.transcript_hypothesis = decoded_output
        return new_transcription
    
    def _construct_prompt(self, states: AgentStates):
        # Construct the prompt for the translation model
        prefix = "<src><tgt> "
        count = 0
        for src_grp, tgt_i in zip(states.src_group_lens[:len(states.tgt_pred_bank)], states.tgt_pred_bank):
            src = " ".join(states.src_sentence_bank[0][count:count+src_grp])
            prefix += f"{src}</tgt> {tgt_i} </src><src><tgt> "
            count += src_grp

        new_src = " ".join(states.src_sentence_bank[0][count:])
        prefix += f"{new_src}</tgt>"
        prompt = f"<start_of_turn>user\nUse the following sentence as context: {states.previous_sentence} Now translate the following sentence from {self.source_lang} to {self.target_lang}<end_of_turn>\n<start_of_turn>model\n {prefix}"
        #assert('<tgt> </tgt>' not in prompt), "Empty translation"
        return prompt
    
    def _translate(self, states: AgentStates):
   
        prompt = self._construct_prompt(states)

        logging.info(f"Prompt: {prompt}")
        logging.info("")

        tokens = self.translation_tokenizer(
            prompt,
            return_tensors="pt",
        )

        input_ids = tokens.input_ids.to(self.device)

        stopping_criteria = ConvStopTokenCriteria(
        tokenizer=self.translation_tokenizer
        )

        output = self.translation_model.generate(
            input_ids,
            do_sample=False,
            stopping_criteria=[stopping_criteria],
        )[0]

        new_translation = self.translation_tokenizer.decode(output[input_ids.shape[1]:-1], skip_special_tokens=False).strip().split()
        
        return " ".join(new_translation)

    def policy(self, states: Optional[AgentStates] = None):
        if states is None:
            states = self.states
        self._ensure_state_attributes(states)
        
        segmenter_action = self.segmenter.policy(states)

        if isinstance(segmenter_action, TranslateAction):
            if (
                segmenter_action.segment_length() >= states.last_transcribed +
                (self.step_length if not segmenter_action.segment_finished else 0)
            ):
                new_transcription = self._transcribe(states, segmenter_action)
                new_translation = ""
                if len(new_transcription) > 0 or (len(states.src_sentence_bank) > 0 and len(states.src_sentence_bank[0]) > 0 and segmenter_action.source_finished):
                    #Handles the case where the previous sentence was more than 1 sentence
                    if states.src_sentence_bank == []:
                        states.src_sentence_bank = [[]]
                    sentence_to_split = states.src_sentence_bank[-1] + new_transcription

                    if self.whisper_language == "en":
                        split_sentence_bank = [sent.text.split() for sent in self.sentence_splitter(" ".join(sentence_to_split)).sents]
                    elif self.whisper_language == "cs":
                        split_sentence_bank = [sent.text.split() for sent in self.sentence_splitter(" ".join(sentence_to_split)).sentences]
                    
                    # Handles case where segmenter splits where no split before and ignores split
                    if len(split_sentence_bank[0]) < len(states.src_sentence_bank[-1]):
                        removed_words = len(states.src_sentence_bank[-1])-len(split_sentence_bank[0])
                        split_sentence_bank = split_sentence_bank
                        for i, bank in enumerate(split_sentence_bank[1:]):
                            split_sentence_bank[0] += bank[:removed_words]
                            split_sentence_bank[i+1] = bank[removed_words:]
                            removed_words -= len(bank[:removed_words])
                            if removed_words == 0:
                                break
                            
                    states.src_sentence_bank[-1] = split_sentence_bank[0]
                    for sent in split_sentence_bank[1:]:
                        if sent != []:
                            states.src_sentence_bank.append(sent)
                    sentence_len = len(states.src_sentence_bank[0])
                    
                    # Edge case for empty src_group_lens; why does this feel like leetcode?
                    if len(states.src_group_lens) == 0:
                        states.src_group_lens.append(0)
                    
                    # Handles combining the first setence into groups
                    text_len = sentence_len - sum(states.src_group_lens[:len(states.tgt_pred_bank)])
                    if text_len > 0:
                        if states.src_group_lens[-1] < self.translation_la_policy:
                            states.src_group_lens[-1] = sentence_len - sum(states.src_group_lens[:len(states.tgt_pred_bank)])
                        else:
                            states.src_group_lens.append(sentence_len - sum(states.src_group_lens[:len(states.tgt_pred_bank)]))

                    # Handles the overflow sentences
                    for sent in states.src_sentence_bank[1:]:
                        states.src_group_lens.append(len(sent))
                    
                    # Check if the first sentence is finished
                    if len(states.tgt_pred_bank) > 0 and sum(states.src_group_lens[:len(states.tgt_pred_bank)]) == sentence_len and (len(states.src_sentence_bank) > 1 or segmenter_action.source_finished):
                        states.previous_sentence = " ".join(states.src_sentence_bank[0]) 
                        states.src_group_lens = states.src_group_lens[len(states.tgt_pred_bank):]
                        states.tgt_pred_bank = []
                        states.src_sentence_bank = states.src_sentence_bank[1:] if len(states.src_sentence_bank) > 1 else [[]]
                        sentence_len = len(states.src_sentence_bank[0])
            
                    logging.info(f"new_transcription: {new_transcription}")
                    while sentence_len - sum(states.src_group_lens[:len(states.tgt_pred_bank)]) >= self.translation_la_policy or len(states.src_sentence_bank) > 1 or segmenter_action.source_finished and len(states.src_sentence_bank[0]) > 0:
                        cur_translation = self._translate(states)
                        states.tgt_pred_bank.append(cur_translation)
                        new_translation += cur_translation + " "

                        if sum(states.src_group_lens[:len(states.tgt_pred_bank)]) == sentence_len and (len(states.src_sentence_bank) > 1 or segmenter_action.source_finished):
                            states.previous_sentence = " ".join(states.src_sentence_bank[0])
                            states.src_group_lens = states.src_group_lens[len(states.tgt_pred_bank):]
                            states.tgt_pred_bank = []
                            states.src_sentence_bank = states.src_sentence_bank[1:] if len(states.src_sentence_bank) > 1 else [[]]
                            sentence_len = len(states.src_sentence_bank[0])
                        
                        if states.src_sentence_bank == []:
                            break

                    
                new_translation = new_translation.strip()
                logging.info(f"Translated: {new_translation}")
                logging.info("")

                if segmenter_action.segment_finished:
                    self._reset_state_for_asr_segment(states)

                if segmenter_action.source_finished:
                    self._ensure_state_attributes(states, reset=True)

                return WriteAction(
                    new_translation,
                    segmenter_action.source_finished,
                )
            else:
                return WriteAction("", False)
        elif isinstance(segmenter_action, ReadAction):
            return segmenter_action # Pass the read action
        else:
            raise ValueError(f"Unknown action type; got {type(segmenter_action)}, expected {TranslateAction} or {ReadAction}")