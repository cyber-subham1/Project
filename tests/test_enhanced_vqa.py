import unittest

from enhanced_vqa import EmotionQuestionAnswerer
from enhanced_vqa.dataset_tools import build_emotion_vqa_samples, state_from_label
from enhanced_vqa.pipeline import EnhancedEmotionVQAPipeline
from enhanced_vqa.question_router import QuestionRouter, QuestionType


class DummyPairModel:
    def predict_scores(self, question, candidates):
        return [0.95 if "happy" in candidate else 0.05 for candidate in candidates]


class EnhancedVQATest(unittest.TestCase):
    def test_presence_question_uses_state(self):
        state = state_from_label("happily_surprised")
        result = EmotionQuestionAnswerer().answer("Is anyone happy?", state)
        self.assertEqual(result.answer, "yes")
        self.assertEqual(result.source, "state_presence")

    def test_count_question_handles_punctuation(self):
        state = state_from_label("sadly_angry")
        result = EmotionQuestionAnswerer().answer("How many people are sad?", state)
        self.assertEqual(result.answer, "1")

    def test_router_detects_plural_emotions(self):
        routed = QuestionRouter().route("What emotions are present?")
        self.assertEqual(routed.question_type, QuestionType.LIST)

    def test_dataset_builder_emits_multitask_samples(self):
        samples = build_emotion_vqa_samples("x.jpg", "fearfully_surprised")
        tasks = {sample.task for sample in samples}
        self.assertIn("basic_presence", tasks)
        self.assertIn("hard_negative_compound", tasks)
        self.assertIn("compound_class", tasks)

    def test_compound_and_component_questions_are_specific(self):
        state = state_from_label("sadly_angry")
        answerer = EmotionQuestionAnswerer()
        self.assertEqual(answerer.answer("What compound emotion is shown?", state).answer, "sadly angry")
        self.assertEqual(answerer.answer("Which basic emotions are present?", state).answer, "sad, angry")

    def test_pipeline_accepts_quora_pair_model_as_architecture_component(self):
        pipeline = EnhancedEmotionVQAPipeline(quora_pair_model=DummyPairModel())
        state = state_from_label("happily_surprised")
        result = pipeline.answer("Could you map this to a similar known question?", state=state)
        self.assertEqual(result.answer, "yes")
        self.assertEqual(result.source, "known_question_quora_pair_model")


if __name__ == "__main__":
    unittest.main()
