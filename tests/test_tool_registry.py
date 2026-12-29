from __future__ import annotations

import asyncio

import pytest

from backend.schemas import ToolCallRequest
from backend.tools.registry import ToolRegistry, ToolSpec


async def _echo(args: dict) -> str:
    return f"ok:{args['x']}"


async def _slow(args: dict) -> str:
    await asyncio.sleep(0.3)
    return "done"


async def _boom(args: dict) -> str:
    raise ValueError("炸了")


def make_registry(**kwargs):
    reg = ToolRegistry(**kwargs)
    reg.register(
        ToolSpec(
            name="echo",
            description="回显",
            parameters={
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
                "additionalProperties": False,
            },
            handler=_echo,
        )
    )
    return reg


def test_specs_shape():
    reg = make_registry()
    specs = reg.specs()
    assert specs[0]["type"] == "function"
    assert specs[0]["function"]["name"] == "echo"
    assert specs[0]["function"]["parameters"]["required"] == ["x"]


def test_duplicate_register_rejected():
    reg = make_registry()
    with pytest.raises(ValueError):
        reg.register(
            ToolSpec(name="echo", description="重复", parameters={"type": "object", "properties": {}}, handler=_echo)
        )


def test_validate_ok():
    reg = make_registry()
    args, err = reg.validate("echo", '{"x": 1}')
    assert err is None and args == {"x": 1}


def test_validate_missing_required():
    reg = make_registry()
    args, err = reg.validate("echo", "{}")
    assert args is None and "校验失败" in err


def test_validate_wrong_type():
    reg = make_registry()
    args, err = reg.validate("echo", '{"x": "abc"}')
    assert args is None and "校验失败" in err


def test_validate_bad_json():
    reg = make_registry()
    args, err = reg.validate("echo", "{not json")
    assert args is None and "不是合法 JSON" in err


def test_validate_unknown_tool():
    reg = make_registry()
    args, err = reg.validate("nope", "{}")
    assert args is None and "未知工具" in err


async def test_call_ok():
    reg = make_registry()
    content, is_error = await reg.call(ToolCallRequest("c1", "echo", '{"x": 7}'))
    assert (content, is_error) == ("ok:7", False)


async def test_call_permission_deny():
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="danger",
            description="禁止",
            parameters={"type": "object", "properties": {}},
            handler=_echo,
            permission="deny",
        )
    )
    content, is_error = await reg.call(ToolCallRequest("c1", "danger", "{}"))
    assert is_error and "拒绝" in content


async def test_call_confirm_denied():
    async def confirm(name, args):
        return False

    reg = ToolRegistry(confirm_handler=confirm)
    reg.register(
        ToolSpec(
            name="ask",
            description="需要确认",
            parameters={"type": "object", "properties": {}},
            handler=_echo,
            permission="confirm",
        )
    )
    content, is_error = await reg.call(ToolCallRequest("c1", "ask", "{}"))
    assert is_error and "用户拒绝" in content


async def test_call_confirm_approved():
    async def confirm(name, args):
        return True

    reg = ToolRegistry(confirm_handler=confirm)
    reg.register(
        ToolSpec(
            name="ask",
            description="需要确认",
            parameters={"type": "object", "properties": {"x": {"type": "integer"}}},
            handler=_echo,
            permission="confirm",
        )
    )
    content, is_error = await reg.call(ToolCallRequest("c1", "ask", '{"x": 1}'))
    assert (content, is_error) == ("ok:1", False)


async def test_call_timeout():
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="slow",
            description="慢",
            parameters={"type": "object", "properties": {}},
            handler=_slow,
            timeout_s=0.05,
        )
    )
    content, is_error = await reg.call(ToolCallRequest("c1", "slow", "{}"))
    assert is_error and "超时" in content


async def test_call_exception_becomes_text():
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="boom",
            description="异常",
            parameters={"type": "object", "properties": {}},
            handler=_boom,
        )
    )
    content, is_error = await reg.call(ToolCallRequest("c1", "boom", "{}"))
    assert is_error and "执行出错" in content and "炸了" in content
