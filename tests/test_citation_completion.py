import copy
import unittest

from src.ai.citation_completion import complete_citations, missing_references
from src.ai.support_check import step_without_reason

EVIDENCE = {ref: text for ref, text in (
    ("LOG-L000001", "Source: UNSW-NB15-compatible network-flow record"), ("LOG-L000002", "Predicted attack category: Backdoor"),
    ("LOG-L000003", "Attack probability: 0.9983"), ("LOG-L000004", "dur: 0.174784"), ("LOG-L000005", "proto: tcp"),
    ("LOG-L000006", "service: http"), ("LOG-L000007", "state: FIN"), ("LOG-L000008", "spkts: 10"), ("LOG-L000009", "dpkts: 8"),
    ("LOG-L000010", "sbytes: 564"), ("LOG-L000011", "dbytes: 354"), ("LOG-L000012", "rate: 19.326835"),
    ("LOG-L000027", "tcprtt: 0.135192"), ("ATTACK-CAND-001", "T1190 Exploit Public-Facing Application"))}


class CitationCompletionTests(unittest.TestCase):
    def missing(self, text, cited=("LOG-L000001",)):
        return [EVIDENCE[r].split(":")[0] for r in missing_references(text, cited, EVIDENCE)]

    def test_adds_the_line_a_statement_names(self):
        self.assertEqual(self.missing("The flow may match patterns of backdoors."), ["Predicted attack category"])
        self.assertEqual(self.missing("A short TCP flow."), ["dur", "proto"])
        self.assertEqual(self.missing("It ended in state FIN after 0.17 seconds."), ["dur", "state"])
        self.assertEqual(self.missing("It had 10 source packets and 8 return packets."), ["spkts", "dpkts"])
        self.assertEqual(self.missing("The source sent 564 bytes; probability 0.9983."), ["Attack probability", "sbytes"])
        self.assertEqual(self.missing("tcprtt was 0.135192."), ["tcprtt"])

    def test_does_not_add_a_line_that_says_something_else(self):
        self.assertEqual(self.missing("This may be a denial-of-service attack over UDP to a DNS service."), [])
        self.assertEqual(self.missing("It had 12 source packets and sent 999 bytes."), [])
        self.assertEqual(self.missing("The server refused; the final review is open."), [])  # "fin" inside a word

    def test_ordinary_words_are_not_field_names(self):
        self.assertEqual(self.missing("The remote service may limit the rate of requests in this state."), [])
        self.assertEqual(self.missing("The record gives service: http and rate: 19.33."), ["service", "rate"])

    def test_cited_lines_and_candidates_are_not_added_again(self):
        self.assertEqual(self.missing("A TCP flow.", ("LOG-L000005",)), [])
        self.assertEqual(self.missing("T1190 may apply."), [])

    def test_only_references_change_and_the_input_is_kept(self):
        response = {"severity": "High", "summary_claims": [{"text": "A TCP flow.", "evidence_refs": ["LOG-L000001"]}],
                    "observed_facts": [{"text": "It sent 564 bytes.", "evidence_refs": ["LOG-L000010"]}], "hypotheses": "broken",
                    "recommended_actions": [{"text": "Check the HTTP logs.", "evidence_refs": None}, "broken"]}
        before = copy.deepcopy(response)
        completed, additions = complete_citations(response, EVIDENCE)
        self.assertEqual(response, before)
        self.assertEqual(additions, [{"field": "summary_claims", "index": 0, "added": ["LOG-L000005"]}])
        self.assertEqual(completed["summary_claims"][0], {"text": "A TCP flow.", "evidence_refs": ["LOG-L000001", "LOG-L000005"]})
        self.assertEqual({k: v for k, v in completed.items() if k != "summary_claims"},
                         {k: v for k, v in before.items() if k != "summary_claims"})

    def test_damaged_references_do_not_crash_it(self):
        response = {"summary_claims": [{"text": "A TCP flow.", "evidence_refs": ["LOG-L000001", ["x"], {"a": 1}, 5]}]}
        completed, additions = complete_citations(response, EVIDENCE)
        self.assertEqual(completed["summary_claims"][0]["evidence_refs"], ["LOG-L000001", ["x"], {"a": 1}, 5, "LOG-L000005"])
        self.assertEqual(len(additions), 1)


class StepWithoutReasonTests(unittest.TestCase):
    CARD = "Predicted attack category: Exploits\nAttack probability: 0.99\nproto: tcp"

    def test_only_neutral_lines_give_no_reason(self):
        self.assertTrue(step_without_reason("proto: tcp\nservice: http", self.CARD))
        for cited in ("proto: tcp\nPredicted attack category: Exploits", "Attack probability: 0.99", "T1190 Exploit Public-Facing Application"):
            self.assertFalse(step_without_reason(cited, self.CARD), cited)

    def test_typed_incidents_are_not_checked(self):
        self.assertFalse(step_without_reason("Failed password for root", "Failed password for root\nAccepted password for root"))

    def test_the_marks_reach_the_statement_they_belong_to(self):
        from app.views.network_flow_view import review_marks

        flags = ["value_not_in_cited_evidence:hypotheses[0]", "field_not_in_cited_evidence:hypotheses[0]", "no_reason_in_cited_evidence:recommended_actions[1]",
                 "human_approval_required_for_action:1", "semantic_entailment_not_verified"]
        self.assertEqual(len(review_marks(flags, "hypotheses", 0)), 2)
        self.assertEqual(review_marks(flags, "recommended_actions", 1), ["its lines give no reason for this step"])
        self.assertEqual(review_marks(flags, "recommended_actions", 0), [])


if __name__ == "__main__":
    unittest.main()
