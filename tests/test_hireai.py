import unittest
from fastapi.testclient import TestClient
from server.main import app, ALLOWED_ORIGINS

client = TestClient(app)


class TestHireAI(unittest.TestCase):
    def test_root(self):
        res = client.get("/")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("HireAI", body["service"])
        self.assertEqual(body["evaluation_mode"], "static_rubric_mock")

    def test_get_problems(self):
        res = client.get("/api/problems/fullstack")
        self.assertEqual(res.status_code, 200)
        self.assertGreater(len(res.json()["problems"]), 0)

    def test_get_problems_unknown_role_returns_404(self):
        res = client.get("/api/problems/nonexistent_role")
        self.assertEqual(res.status_code, 404)

    def test_cors_does_not_allow_wildcard_with_credentials(self):
        self.assertNotIn("*", ALLOWED_ORIGINS)
        res = client.options(
            "/api/evaluate",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertNotEqual(res.headers.get("access-control-allow-origin"), "*")
        self.assertIsNone(res.headers.get("access-control-allow-origin"))

        allowed_res = client.options(
            "/api/evaluate",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(allowed_res.headers.get("access-control-allow-origin"), "http://localhost:3000")
        self.assertEqual(allowed_res.headers.get("access-control-allow-credentials"), "true")

    def test_evaluate_optimal_code(self):
        payload = {
            "role": "fullstack",
            "problemId": 2,
            "userCode": "def two_sum(nums, target):\n    seen = {}\n    for i, num in enumerate(nums):\n        diff = target - num\n        if diff in seen:\n            return [seen[diff], i]\n        seen[num] = i\n    return []",
            "spokenExplanation": "I am using a hash map to achieve single-pass O(N) time complexity.",
        }
        res = client.post("/api/evaluate", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreaterEqual(data["overallScore"], 80)
        self.assertIn("Hire", data["verdict"])
        self.assertEqual(data["evaluationMode"], "static_rubric_mock")
        self.assertIn("NOT executed", data["disclaimer"])

    def test_evaluate_single_brace_does_not_score_strong_hire(self):
        for fake_code in ["{", "{" * 60, "# padding comment\n" * 4 + "{"]:
            res = client.post(
                "/api/evaluate",
                json={
                    "role": "fullstack",
                    "problemId": 2,
                    "userCode": fake_code,
                    "spokenExplanation": "hash map dictionary solution",
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertLess(data["overallScore"], 50, f"Unexpectedly high score for {fake_code!r}: {data}")
            self.assertNotIn("Hire", data["verdict"])

    def test_evaluate_stub_and_nested_loop(self):
        stub = client.post(
            "/api/evaluate",
            json={
                "role": "fullstack",
                "problemId": 2,
                "userCode": "def two_sum(nums, target):\n    pass\n",
                "spokenExplanation": "",
            },
        )
        self.assertEqual(stub.status_code, 200)
        self.assertLess(stub.json()["overallScore"], 40)

        nested = client.post(
            "/api/evaluate",
            json={
                "role": "fullstack",
                "problemId": 2,
                "userCode": "def two_sum(nums, target):\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if nums[i] + nums[j] == target:\n                return [i, j]\n    return []",
                "spokenExplanation": "Brute force nested loop.",
            },
        )
        self.assertEqual(nested.status_code, 200)
        self.assertIn("O(N^2)", nested.json()["timeComplexity"])

    def test_evaluate_input_validation(self):
        blank = client.post(
            "/api/evaluate",
            json={"role": "fullstack", "problemId": 2, "userCode": "   "},
        )
        self.assertEqual(blank.status_code, 422)

        bad_problem = client.post(
            "/api/evaluate",
            json={"role": "fullstack", "problemId": 999, "userCode": "def f():\n    return 1"},
        )
        self.assertEqual(bad_problem.status_code, 404)

        bad_role = client.post(
            "/api/evaluate",
            json={"role": "unknown", "problemId": 1, "userCode": "def f():\n    return 1"},
        )
        self.assertEqual(bad_role.status_code, 404)

        bad_id = client.post(
            "/api/evaluate",
            json={"role": "fullstack", "problemId": 0, "userCode": "def f():\n    return 1"},
        )
        self.assertEqual(bad_id.status_code, 422)


if __name__ == "__main__":
    unittest.main()
