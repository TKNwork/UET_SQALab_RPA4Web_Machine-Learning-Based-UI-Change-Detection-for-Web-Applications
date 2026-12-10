import unittest

from evaluate import evaluate, overlap, score, summarize


def target(box, event=None):
    return {"bbox": box, "event_id": event}


class PaperEvaluationTests(unittest.TestCase):
    def test_britannica_one_envelope_covers_both_regions(self):
        envelope = [[661, 268, 1220, 319]]
        boxes = [[663, 269, 818, 317], [1063, 269, 1218, 317]]
        for box in boxes:
            iou, ccr = overlap(envelope, box)
            self.assertAlmostEqual(iou, 0.261, places=3)
            self.assertEqual(ccr, 1)
        result = score([envelope], [target(box, "button") for box in boxes], .30, .50)
        final = summarize({"031": result})
        self.assertEqual((final["coverage"], final["recall"], final["event_recall"]), (1, .5, 1))

    def test_union_excludes_gap_and_does_not_double_count(self):
        self.assertEqual(overlap([[0, 0, 5, 5], [10, 0, 15, 5]], [5, 0, 10, 5]), (0, 0))
        self.assertEqual(overlap([[0, 0, 5, 5], [0, 0, 5, 5]], [0, 0, 5, 5]), (1, 1))

    def test_assignment_prioritizes_count_over_best_individual_iou(self):
        targets = [target([0, 0, 10, 10]), target([5, 0, 15, 10])]
        result = score([[[0, 0, 10, 10]], [[0, 0, 4, 10]]], targets, .30, .50)
        self.assertEqual(result["matches"], [[0, 1], [1, 0]])

    def test_empty_predictions_still_counts_a_miss(self):
        result = summarize({"000": score([], [target([0, 0, 10, 10])], .30, .50)})
        self.assertEqual((result["coverage"], result["recall"], result["f1"]), (0, 0, 0))
        self.assertIsNone(result["precision"])

    def test_empty_labels_still_counts_predictions(self):
        result = summarize({"000": score([[[0, 0, 10, 10]]], [], .30, .50)})
        self.assertEqual((result["precision"], result["f1"]), (0, 0))
        self.assertIsNone(result["recall"])

    def test_incomplete_event_ids_withhold_event_recall(self):
        result = score([[[0, 0, 10, 10]]], [target([0, 0, 10, 10], "known"), target([20, 0, 30, 10])],
                       .30, .50)
        self.assertIsNone(summarize({"000": result})["event_recall"])

    def test_missing_pair_is_not_scored_as_empty(self):
        with self.assertRaisesRegex(ValueError, "Missing predictions"):
            evaluate({"000": 0}, {}, {"000": []}, .30, .50)
