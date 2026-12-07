"""대시보드 → FastAPI HTTP 클라이언트.

대시보드는 모델 파일을 직접 로드하지 않는다 (MSA). 모든 추론/지표 조회는 이 클라이언트를 통한다.
"""

from __future__ import annotations

from typing import Any

import requests

from src.config import get_settings


class ApiError(RuntimeError):
    """API 오류 응답 (상태 코드와 detail 메시지)."""


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 10.0) -> None:
        self.base_url = (base_url or get_settings().api_url).rstrip("/")
        self.timeout = timeout

    def _raw(
        self, method: str, path: str, timeout: float | None = None, **kwargs
    ) -> requests.Response:
        response = requests.request(
            method, f"{self.base_url}{path}", timeout=timeout or self.timeout, **kwargs
        )
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(f"{method} {path} → {response.status_code}: {detail}")
        return response

    def _request(self, method: str, path: str, **kwargs) -> Any:
        return self._raw(method, path, **kwargs).json()

    def _get(self, path: str, **params) -> Any:
        return self._request("GET", path, params={k: v for k, v in params.items() if v is not None})

    def _post(self, path: str, payload: dict) -> Any:
        return self._request("POST", path, json=payload)

    def health(self) -> dict:
        return self._get("/health")

    def features(self) -> dict:
        return self._get("/features")

    def examples(self) -> list[dict]:
        """/predict 입력 예시 (OpenAPI 스키마의 CreditApplication examples)."""
        schema = self._get("/openapi.json")
        return schema["components"]["schemas"]["CreditApplication"].get("examples", [])

    def predict(self, payload: dict) -> dict:
        return self._post("/predict", payload)

    def explain(self, payload: dict) -> dict:
        return self._post("/explain", payload)

    def explain_global(self) -> dict:
        return self._get("/explain/global")

    def summary_plot(self, lang: str = "ko") -> bytes:
        """SHAP Summary Plot PNG (test 세트, 상위 15개 변수)."""
        return self._raw("GET", "/explain/global/summary-plot", params={"lang": lang}).content

    def fairness(self, attribute: str | None = None) -> dict:
        return self._get("/fairness", attribute=attribute)

    def mitigation(self) -> dict:
        return self._get("/fairness/mitigation")

    def metrics(self) -> dict:
        return self._get("/metrics")

    def anova(self) -> dict:
        return self._get("/anova")

    def recourse(self, payload: dict, horizon: int, timeout: float | None = None) -> dict:
        """DiCE 승인 경로 (서버가 바로 탐색하므로 다른 요청보다 오래 걸릴 수 있다)."""
        return self._request(
            "POST", "/recourse", json=payload, params={"horizon": horizon}, timeout=timeout
        )

    def lifecycle_summary(self) -> dict:
        """승인 후 관리 (소액 한도, B-score 재평가, 개선 안내) 요약, 미리 계산한 값."""
        return self._get("/lifecycle/summary")

    def lifecycle_presets(self) -> dict:
        """승인 후 12개월 이용 기록 예시."""
        return self._get("/lifecycle/presets")

    def lifecycle_review(self, application: dict, months: list[dict]) -> dict:
        """고객 한 명: 첫 한도 → 12개월 기록으로 B-score 재평가 → 한도 조정, 이유, 개선 안내."""
        return self._post("/lifecycle/review", {"application": application, "months": months})
