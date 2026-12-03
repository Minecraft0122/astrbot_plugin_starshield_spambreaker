import unittest

from spam_detector import SpamDetector, normalize_text


class SpamDetectorTests(unittest.TestCase):
    def make_detector(self, **overrides):
        config = {
            "near_duplicate_min_chars": 12,
            "near_duplicate_prefix_ratio": 0.65,
            "near_duplicate_max_suffix_chars": 48,
        }
        config.update(overrides)
        return SpamDetector(config)

    def test_normalization_removes_invisible_formatting(self):
        self.assertEqual(
            normalize_text("  ＡＢＣ\u200b\n123  "),
            "abc 123",
        )

    def test_configured_keyword_matches_chinese_and_pinyin(self):
        detector = self.make_detector(banned_words="傻逼\n我操")
        self.assertEqual(
            detector.check("group:user", "你这个傻逼", timestamp=0).reason,
            "banned_keyword",
        )
        self.assertEqual(
            detector.check("group:user", "shabi", timestamp=1).reason,
            "banned_keyword",
        )
        self.assertEqual(
            detector.check("group:user", "nihao", timestamp=2).blocked,
            False,
        )
        self.assertEqual(
            detector.check("group:user", "nihaoshabi", timestamp=3).reason,
            "banned_keyword",
        )

    def test_builtin_keyword_is_enabled_by_default(self):
        detector = self.make_detector()
        self.assertEqual(
            detector.check("group:user", "傻逼", timestamp=0).reason,
            "banned_keyword",
        )

    def test_builtin_keyword_remains_active_when_saved_list_is_empty(self):
        detector = self.make_detector(banned_words=[])
        self.assertEqual(detector.check("group:user", "fuck", timestamp=0).reason, "banned_keyword")

    def test_separator_only_keywords_do_not_match_every_message(self):
        for keyword in ("!!!", "---", "\u200b"):
            with self.subTest(keyword=keyword):
                detector = self.make_detector(banned_words=[keyword])
                self.assertFalse(detector.check("u", "ordinary chat", timestamp=0).blocked)
        detector = self.make_detector(banned_words=["!!!"])
        self.assertEqual(detector.check("u", "hello!!!", timestamp=0).reason, "banned_keyword")

    def test_default_words_allow_broad_normal_discussion(self):
        for text in ("如何举报外挂", "如何防止作弊", "清理垃圾文件", "滚蛋这个词是什么意思"):
            with self.subTest(text=text):
                self.assertFalse(self.make_detector().check("u", text, timestamp=0).blocked)
        self.assertEqual(self.make_detector().check("u", "出售外挂", timestamp=0).reason, "banned_keyword")

    def test_schema_defaults_match_detector_defaults(self):
        import json
        from pathlib import Path
        from spam_detector import DEFAULT_BANNED_WORDS

        schema = json.loads((Path(__file__).resolve().parents[1] / "_conf_schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["banned_words"]["default"], list(DEFAULT_BANNED_WORDS))

    def test_list_and_legacy_text_keyword_configurations_are_supported(self):
        list_detector = self.make_detector(banned_words=["自定义词"])
        text_detector = self.make_detector(banned_words="自定义词\n另一个词")
        self.assertTrue(list_detector.check("group:user", "自定义词", timestamp=0).blocked)
        self.assertTrue(text_detector.check("group:user", "另一个词", timestamp=0).blocked)

    def test_pinyin_keyword_detection_can_be_disabled(self):
        detector = self.make_detector(
            banned_words="傻逼", enable_pinyin_keywords=False
        )
        self.assertFalse(detector.check("group:user", "shabi", timestamp=0).blocked)
        self.assertEqual(detector.check("group:user", "傻逼", timestamp=1).reason, "banned_keyword")
        self.assertEqual(self.make_detector(enable_pinyin_keywords=False).check("u", "fuck").reason, "banned_keyword")

    def test_migrated_empty_keyword_list_stays_empty(self):
        detector = self.make_detector(banned_words=[], initialize_banned_words=False)
        self.assertFalse(detector.check("u", "fuck").blocked)

    def test_keyword_detects_newline_split_hanzi(self):
        detector = self.make_detector(banned_words="调教\n你妈")
        self.assertEqual(
            detector.check("group:user", "调\n教", timestamp=0).reason,
            "banned_keyword",
        )
        self.assertEqual(
            detector.check("group:user", "你\n妈", timestamp=1).reason,
            "banned_keyword",
        )

    def test_keyword_detects_obfuscation_variants(self):
        detector = self.make_detector(banned_words="调教\n傻逼")
        for text in ("调1教", "调！教", "s h a b i", "sh4bi", "ѕhаbi", "shàbī"):
            with self.subTest(text=text):
                self.assertTrue(detector.check("group:user", text, timestamp=0).blocked)

    def test_pinyin_lookalike_mapping_does_not_match_unrelated_word(self):
        detector = self.make_detector(banned_words="傻逼")
        self.assertFalse(detector.check("group:user", "shape", timestamp=0).blocked)

    def test_single_ascii_letter_keyword_does_not_match_ordinary_text(self):
        detector = self.make_detector(banned_words=["t", "fuck", "操"])
        self.assertFalse(
            detector.check("group:user", "subserver emoji text", timestamp=0).blocked
        )
        self.assertFalse(detector.check("group:user", "t", timestamp=1).blocked)
        self.assertEqual(
            detector.check("group:user", "fuck", timestamp=2).reason,
            "banned_keyword",
        )
        self.assertEqual(
            detector.check("group:user", "操", timestamp=3).reason,
            "banned_keyword",
        )
        self.assertEqual(
            self.make_detector(banned_words=["7"]).check(
                "group:user", "version 7", timestamp=4
            ).reason,
            "banned_keyword",
        )

    def test_homophone_inside_a_larger_chinese_phrase_is_not_a_pinyin_match(self):
        detector = self.make_detector(banned_words="妈的")
        self.assertFalse(detector.check("group:user", "干嘛的", timestamp=0).blocked)

    def test_whitespace_only_message_is_blocked(self):
        detector = self.make_detector()
        for text in ("", "   ", "\n", " \t\r\n \u3000", "\u200b\u200b"):
            with self.subTest(text=repr(text)):
                self.assertEqual(
                    detector.check("group:user", text, timestamp=0).reason,
                    "blank_message",
                )

    def test_excessive_blank_lines_are_blocked(self):
        detector = self.make_detector(max_consecutive_blank_lines=4)
        self.assertEqual(
            detector.check("group:user", "正文\n\n\n\n\n更多正文", timestamp=0).reason,
            "excessive_blank_lines",
        )
        self.assertFalse(
            detector.check("other:user", "正文\n\n更多正文", timestamp=0).blocked
        )

    def test_zero_width_characters_do_not_hide_blank_lines(self):
        detector = self.make_detector(max_consecutive_blank_lines=4)
        text = "正文\n\u200b\n\u2060\n\u200b\n\u2060\n正文"
        self.assertEqual(
            detector.check("group:user", text, timestamp=0).reason,
            "excessive_blank_lines",
        )

    def test_blank_message_detection_can_be_disabled(self):
        detector = self.make_detector(enable_blank_message_detection=False)
        self.assertFalse(detector.check("group:user", " \n ", timestamp=0).blocked)

    def test_second_exact_message_is_blocked(self):
        detector = self.make_detector()
        self.assertFalse(
            detector.check(
                "group:user", "请注意这条消息", message_id="m1", timestamp=0
            ).blocked
        )
        decision = detector.check(
            "group:user", "请注意这条消息", message_id="m2", timestamp=1
        )
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "exact_duplicate")
        self.assertEqual(decision.message_ids, ("m2",))

    def test_exact_duplicate_outside_short_window_is_allowed(self):
        detector = self.make_detector(exact_duplicate_window_seconds=5)
        detector.check("group:user", "请注意这条消息", timestamp=0)
        decision = detector.check("group:user", "请注意这条消息", timestamp=6)
        self.assertFalse(decision.blocked)

    def test_non_consecutive_duplicate_within_window_is_blocked(self):
        detector = self.make_detector()
        detector.check("group:user", "第一条消息", timestamp=0)
        detector.check("group:user", "第二条消息", timestamp=1)
        decision = detector.check("group:user", "第一条消息", timestamp=2)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "exact_duplicate")

    def test_blocked_messages_do_not_enter_history(self):
        detector = self.make_detector(enable_long_message_burst=False)
        detector.check("group:user", "第一条消息", timestamp=0)
        self.assertTrue(detector.check("group:user", "第一条消息", timestamp=1).blocked)
        self.assertFalse(detector.check("group:user", "第二条消息", timestamp=2).blocked)

    def test_long_message_burst_blocks_threshold_message(self):
        detector = self.make_detector(
            enable_long_message_burst=True,
            enable_repeated_content=False,
            enable_near_duplicate=False,
            long_message_min_chars=32,
            long_message_max_messages=3,
            long_message_window_seconds=10,
        )
        message = "长" * 32
        self.assertFalse(detector.check("group:user", message, timestamp=0).blocked)
        self.assertFalse(detector.check("group:user", message + "1", timestamp=2).blocked)
        decision = detector.check("group:user", message + "2", timestamp=3)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "long_message_burst")

    def test_long_message_burst_expires(self):
        detector = self.make_detector(
            enable_repeated_content=False,
            enable_near_duplicate=False,
            long_message_min_chars=32,
            long_message_max_messages=3,
            long_message_window_seconds=5,
        )
        message = "长" * 32
        detector.check("group:user", message, timestamp=0)
        detector.check("group:user", message + "1", timestamp=1)
        self.assertFalse(detector.check("group:user", message + "2", timestamp=7).blocked)

    def test_random_suffix_is_near_duplicate(self):
        detector = self.make_detector()
        base = "服务器什么时候重启以及维护安排请看公告请所有成员提前做好准备"
        detector.check("group:user", base + "-a81k2", message_id="m1", timestamp=0)
        decision = detector.check(
            "group:user", base + "-zP93x", message_id="m2", timestamp=1
        )
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "near_duplicate")
        self.assertEqual(decision.message_ids, ("m2",))

    def test_near_duplicate_outside_short_window_is_allowed(self):
        detector = self.make_detector(near_duplicate_window_seconds=5)
        base = "服务器什么时候重启以及维护安排请看公告请所有成员提前做好准备"
        detector.check("group:user", base + "-a81k2", timestamp=0)
        decision = detector.check("group:user", base + "-zP93x", timestamp=6)
        self.assertFalse(decision.blocked)

    def test_lowercase_random_suffix_is_near_duplicate(self):
        detector = self.make_detector(near_duplicate_min_chars=8)
        detector.check("group:user", "请大家在群里保持安静-aqwer", timestamp=0)
        decision = detector.check(
            "group:user", "请大家在群里保持安静-zmnbv", timestamp=1
        )
        self.assertTrue(decision.blocked)

    def test_short_changing_ascii_suffix_is_near_duplicate(self):
        detector = self.make_detector()
        base = "请所有成员按照公告安排完成本次维护准备工作"
        detector.check("group:user", base + "a", timestamp=0)
        decision = detector.check("group:user", base + "b", timestamp=1)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "near_duplicate")

    def test_short_changing_unicode_suffix_is_near_duplicate(self):
        detector = self.make_detector()
        base = "请所有成员按照公告安排完成本次维护准备工作"
        detector.check("group:user", base + "鰯鱟麤龘", timestamp=0)
        decision = detector.check("group:user", base + "麤龘鰯鱟", timestamp=1)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "near_duplicate")

    def test_long_random_suffix_is_near_duplicate(self):
        detector = self.make_detector()
        base = "服务器什么时候重启以及维护安排请看公告请所有成员提前做好准备" * 3
        detector.check("group:user", base + "-a1B2" * 8, timestamp=0)
        decision = detector.check("group:user", base + "-z9X8" * 8, timestamp=1)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "near_duplicate")

    def test_varied_unicode_suffix_is_near_duplicate(self):
        detector = self.make_detector(near_duplicate_min_chars=8)
        detector.check("group:user", "请大家在群里保持安静-鰯鱟麤龘龗", timestamp=0)
        decision = detector.check(
            "group:user", "请大家在群里保持安静-麤龘龗鰯鱟", timestamp=1
        )
        self.assertTrue(decision.blocked)

    def test_short_messages_are_not_near_duplicate(self):
        detector = self.make_detector()
        detector.check("group:user", "ok-1", timestamp=0)
        decision = detector.check("group:user", "ok-2", timestamp=1)
        self.assertFalse(decision.blocked)

    def test_short_body_with_random_suffix_is_near_duplicate(self):
        detector = self.make_detector(
            near_duplicate_min_chars=8,
            near_duplicate_prefix_ratio=0.65,
        )
        detector.check("group:user", "请大家在群里保持安静-a81k2", timestamp=0)
        decision = detector.check(
            "group:user", "请大家在群里保持安静-zP93x", timestamp=1
        )
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "near_duplicate")

    def test_meaningfully_different_tail_is_not_near_duplicate(self):
        detector = self.make_detector()
        detector.check(
            "group:user", "服务器什么时候重启以及维护安排请看公告", timestamp=0
        )
        decision = detector.check(
            "group:user", "服务器什么时候维护以及重启安排请看公告", timestamp=1
        )
        self.assertFalse(decision.blocked)

    def test_meaningful_chinese_suffix_is_not_near_duplicate(self):
        detector = self.make_detector()
        detector.check("group:user", "请大家注意群规并保持文明发言", timestamp=0)
        decision = detector.check(
            "group:user", "请大家注意群规并保持文明发言谢谢", timestamp=1
        )
        self.assertFalse(decision.blocked)

    def test_repeated_phrase_is_blocked(self):
        detector = self.make_detector()
        decision = detector.check("group:user", "神经病" * 12, timestamp=0)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "repeated_content")

    def test_repeated_phrase_with_prefix_is_blocked(self):
        detector = self.make_detector()
        decision = detector.check("group:user", "警告：" + "神经病" * 10, timestamp=0)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "repeated_content")

    def test_repeated_phrase_with_spaces_is_blocked(self):
        detector = self.make_detector()
        decision = detector.check("group:user", "神经病 " * 10, timestamp=0)
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "repeated_content")

    def test_repeated_phrase_in_middle_of_long_message_is_blocked(self):
        detector = self.make_detector(repeat_scan_chars=1000)
        prefix = "".join(chr(0x4E00 + index) for index in range(300))
        suffix = "".join(chr(0x5200 + index) for index in range(300))
        decision = detector.check(
            "group:user",
            prefix + ("神经病" * 300) + suffix,
            timestamp=0,
        )
        self.assertTrue(decision.blocked)
        self.assertEqual(decision.reason, "repeated_content")

    def test_small_repetition_is_not_blocked(self):
        detector = self.make_detector()
        decision = detector.check("group:user", "哈哈哈哈", timestamp=0)
        self.assertFalse(decision.blocked)

    def test_different_long_messages_in_short_window_are_allowed(self):
        detector = self.make_detector(enable_long_message_burst=False)
        for index in range(3):
            text = "".join(
                chr(0x4E00 + index * 600 + offset) for offset in range(500)
            )
            decision = detector.check("group:user", text, timestamp=index)
            self.assertFalse(decision.blocked)

    def test_sender_state_is_isolated(self):
        detector = self.make_detector()
        detector.check("group:a", "相同消息", timestamp=0)
        self.assertFalse(detector.check("group:b", "相同消息", timestamp=1).blocked)

    def test_cache_expires(self):
        detector = self.make_detector(
            exact_duplicate_window_seconds=2, cache_ttl_seconds=2
        )
        detector.check("group:user", "相同消息", timestamp=0)
        decision = detector.check("group:user", "相同消息", timestamp=3)
        self.assertFalse(decision.blocked)


if __name__ == "__main__":
    unittest.main()
