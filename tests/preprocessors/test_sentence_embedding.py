import tempfile
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from modelscope.preprocessors.nlp.sentence_embedding_preprocessor import \
    SentenceEmbeddingTransformersPreprocessor


class SentenceEmbeddingPreprocessorTest(unittest.TestCase):

    def test_eos_precedes_padding_in_lists_and_tensors(self):
        vocab = {'[PAD]': 0, '[UNK]': 1, '[EOS]': 2, 'text': 3}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token='[PAD]', unk_token='[UNK]')
        data = {'source_sentence': ['text', 'text text text']}
        with tempfile.TemporaryDirectory() as model_dir:
            fast_tokenizer.save_pretrained(model_dir)
            for options in ({}, {'sequence_length': 3}, {'max_length': 6}):
                with self.subTest(options=options):
                    processor = SentenceEmbeddingTransformersPreprocessor(
                        model_dir, eoq='[EOS]', **options)
                    rows = processor(data, return_tensors=None)['query']
                    tensors = processor(data, return_tensors='pt')['query']
                    self.assertEqual(rows['input_ids'][0][:2], [3, 2])
                    for key in ('input_ids', 'attention_mask'):
                        self.assertEqual(rows[key], tensors[key].tolist())
