# 文件路径: camel/models/openai_model.py
import os
from typing import Any, Dict, List, Optional, Union
from openai import OpenAI, Stream
from camel.configs import OPENAI_API_PARAMS
from camel.messages import OpenAIMessage
from camel.models import BaseModelBackend
from camel.types import ChatCompletion, ChatCompletionChunk, ModelType
from camel.utils import BaseTokenCounter, OpenAITokenCounter, api_keys_required


class OpenAIModel(BaseModelBackend):
    def __init__(
            self,
            model_type: ModelType,
            model_config_dict: Dict[str, Any],
            api_key: Optional[str] = None,
            url: Optional[str] = None,
            token_counter: Optional[BaseTokenCounter] = None,
    ) -> None:
        super().__init__(model_type, model_config_dict, api_key, url, token_counter)
        # 优先读取 OPENAI_API_BASE_URL 环境变变量
        self._url = url or os.environ.get("OPENAI_API_BASE_URL") or os.environ.get("OPENAI_API_BASE")
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client = OpenAI(
            timeout=60,
            max_retries=3,
            base_url=self._url,
            api_key=self._api_key,
        )

    @property
    def token_counter(self) -> BaseTokenCounter:
        if not self._token_counter:
            self._token_counter = OpenAITokenCounter(self.model_type)
        return self._token_counter

    @api_keys_required("OPENAI_API_KEY")
    def run(
            self,
            messages: List[OpenAIMessage],
    ) -> Union[ChatCompletion, Stream[ChatCompletionChunk]]:
        # 核心修改：如果设置了 MODEL_NAME，则强制使用它（解决 DeepSeek 的模型名识别问题）
        target_model = os.getenv("MODEL_NAME", self.model_type.value)

        response = self._client.chat.completions.create(
            messages=messages,
            model=target_model,
            **self.model_config_dict,
        )
        return response

    def check_model_config(self):
        for param in self.model_config_dict:
            if param not in OPENAI_API_PARAMS:
                raise ValueError(f"Unexpected argument `{param}` is input into OpenAI model backend.")

    @property
    def stream(self) -> bool:
        return self.model_config_dict.get('stream', False)