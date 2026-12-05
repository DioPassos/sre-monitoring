import io
import json
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from collect_slo_problems import collect_problems
from collect_slo_features import SERVICE_ID


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class CollectSLOProblemsTests(unittest.TestCase):
    @patch("collect_slo_problems.urllib.request.urlopen")
    def test_paginates_and_keeps_only_problems_affecting_service(
        self, mock_urlopen
    ):
        first_page = {
            "problems": [
                {
                    "problemId": "problem-1",
                    "displayId": "P-1",
                    "title": "Frontend error rate",
                    "impactLevel": "APPLICATION",
                    "severityLevel": "ERROR",
                    "status": "CLOSED",
                    "startTime": 1_798_900_000_000,
                    "endTime": 1_798_900_060_000,
                    "rootCauseEntity": {
                        "entityId": "SERVICE-PAYMENT",
                        "name": "astroshop-payment",
                    },
                    "affectedEntities": [
                        {
                            "entityId": {"id": SERVICE_ID, "type": "SERVICE"},
                            "name": "astroshop-frontend",
                        }
                    ],
                },
                {
                    "problemId": "problem-2",
                    "affectedEntities": [
                        {"entityId": "SERVICE-OTHER", "name": "other"}
                    ],
                },
            ],
            "nextPageKey": "page-token",
        }
        second_page = {
            "problems": [
                {
                    "problemId": "problem-3",
                    "startTime": 1_798_900_000_000,
                    "rootCauseEntity": {
                        "entityId": {"entityId": SERVICE_ID},
                        "name": "astroshop-frontend",
                    },
                }
            ]
        }
        mock_urlopen.side_effect = [
            FakeResponse(json.dumps(first_page).encode()),
            FakeResponse(json.dumps(second_page).encode()),
        ]

        rows, total_received = collect_problems(
            "https://example.dynatrace.com", "local-token"
        )

        self.assertEqual(total_received, 3)
        self.assertEqual([row["problem_id"] for row in rows], [
            "problem-1",
            "problem-3",
        ])
        self.assertEqual(rows[0]["root_cause_entity_name"], "astroshop-payment")
        self.assertEqual(rows[0]["affected_entity_names"], '["astroshop-frontend"]')
        self.assertEqual(
            rows[0]["affected_entity_ids"], f'["{SERVICE_ID}"]'
        )
        self.assertEqual(rows[1]["root_cause_entity_id"], SERVICE_ID)
        self.assertTrue(rows[0]["start_time_utc"].endswith("Z"))
        self.assertEqual(rows[1]["end_time_utc"], "")

        first_url = urlparse(mock_urlopen.call_args_list[0].args[0].full_url)
        second_url = urlparse(mock_urlopen.call_args_list[1].args[0].full_url)
        self.assertEqual(
            parse_qs(first_url.query),
            {"from": ["now-30d"], "to": ["now"], "pageSize": ["100"]},
        )
        self.assertEqual(
            parse_qs(second_url.query), {"nextPageKey": ["page-token"]}
        )

    def test_rejects_repeated_pagination_key(self):
        payload = {"problems": [], "nextPageKey": "repeat"}
        with patch(
            "collect_slo_problems.fetch_page",
            side_effect=[payload, payload],
        ):
            with self.assertRaisesRegex(RuntimeError, "repeated"):
                collect_problems("https://example.dynatrace.com", "token")


if __name__ == "__main__":
    unittest.main()
