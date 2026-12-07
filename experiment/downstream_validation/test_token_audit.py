import unittest

from .token_audit import byte_alphabet, decode_bytes


class TokenAuditTests(unittest.TestCase):
    def setUp(self):
        self.alphabet = byte_alphabet()

    def token(self, text):
        return "".join(self.alphabet[value] for value in text.encode("utf-8"))

    def test_complete_character_roundtrip_and_stop_token(self):
        vocab = {1: self.token("歔"), 2: self.token("欷"), 3: "<|im_end|>"}
        decoded, errors = decode_bytes([1, 2, 3], vocab, {3}, self.alphabet)
        self.assertEqual(decoded, "歔欷<|im_end|>")
        self.assertEqual(errors, [])

    def test_valid_split_utf8_is_not_misclassified(self):
        vocab = {index: self.alphabet[value] for index, value in enumerate("僶".encode("utf-8"))}
        decoded, errors = decode_bytes([0, 1, 2], vocab, set(), self.alphabet)
        self.assertEqual(decoded, "僶")
        self.assertEqual(errors, [])

    def test_isolated_continuation_bytes_identify_actual_ids(self):
        vocab = {242: self.alphabet[0x94], 222: self.alphabet[0x80]}
        decoded, errors = decode_bytes([242, 222], vocab, set(), self.alphabet)
        self.assertEqual(decoded, "\ufffd\ufffd")
        self.assertEqual([x["tokens"][0]["id"] for x in errors], [242, 222])

    def test_special_tokens_do_not_join_incomplete_byte_sequences(self):
        vocab = {1: self.alphabet[0xE6], 2: "<|im_end|>", 3: self.alphabet[0x94]}
        decoded, errors = decode_bytes([1, 2, 3], vocab, {2}, self.alphabet)
        self.assertEqual(decoded, "\ufffd<|im_end|>\ufffd")
        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()
