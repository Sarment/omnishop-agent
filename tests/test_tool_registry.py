from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from omnishop.agent.harness import Agent, PRIVATE_TOOLS, TOOL_CONTRACTS, valid_args
from omnishop.agent.tool_specs import TOOL_REGISTRY
from omnishop.agent.tools import AccessContext
from omnishop.runtime.tool_registry import ToolRegistry, ToolSpec


def fixture_spec():
    return ToolSpec('echo', '1.0.0', {'text': 'input text'}, ('text',), 'public', 'read', True,
                    lambda args: isinstance(args, dict) and set(args) == {'text'} and isinstance(args['text'], str))


def test_non_shopping_declaration_registers_without_business_imports():
    spec = fixture_spec()
    registry = ToolRegistry([spec])
    assert registry.discover(owner_id=None, order_read_granted=False)['echo']['version'] == '1.0.0'
    assert spec.validator({'text': 'hello'}) is True
    assert spec.validator({'text': 5}) is False
    assert registry.get('missing') is None
    assert registry.get([]) is None


def test_registry_and_tool_argument_declarations_cannot_be_mutated_through_input():
    fields = {'text': 'original text'}
    spec = replace(fixture_spec(), arguments=fields)
    fields['text'] = 'mutated'
    registry = ToolRegistry([spec])
    assert spec.arguments['text'] == 'original text'
    with pytest.raises(TypeError):
        registry.specs['echo'] = spec
    with pytest.raises(TypeError):
        spec.arguments['text'] = 'mutated'


@pytest.mark.parametrize('change', [
    {'version': ''}, {'name': 'bad name'}, {'required': ('missing',)},
    {'access_scope': 'unknown'}, {'effect': 'unknown'}, {'validator': None},
    {'effect': 'write', 'retry_safe': True},
])
def test_incomplete_or_unsafe_tool_declarations_are_rejected(change):
    with pytest.raises(ValueError):
        replace(fixture_spec(), **change)


def test_duplicate_tool_registration_is_rejected():
    with pytest.raises(ValueError):
        ToolRegistry([fixture_spec(), fixture_spec()])


def test_every_shopping_contract_has_one_versioned_policy():
    assert set(TOOL_REGISTRY.specs) == set(TOOL_CONTRACTS)
    expected_private = {'search_orders', 'get_order_details', 'analyze_orders', 'check_after_sales',
                        'draft_after_sales', 'submit_after_sales', 'get_after_sales_request', 'list_after_sales_requests'}
    assert PRIVATE_TOOLS == expected_private
    assert {name for name, spec in TOOL_REGISTRY.specs.items() if spec.effect == 'write'} == {'draft_after_sales', 'submit_after_sales'}
    for name, spec in TOOL_REGISTRY.specs.items():
        assert spec.arguments == TOOL_CONTRACTS[name][0]
        assert spec.required == TOOL_CONTRACTS[name][1]
        assert spec.retry_safe is (spec.effect == 'read')


@pytest.mark.parametrize('owner,grant', [(None, True), ('owner', False), ('', True), ('owner', 1)])
def test_discovery_does_not_advertise_private_tools_without_trusted_access(owner, grant):
    public = TOOL_REGISTRY.discover(owner_id=owner, order_read_granted=grant)
    assert not PRIVATE_TOOLS.intersection(public)
    assert 'search_catalog' in public


def test_authorized_discovery_contains_effect_scope_and_version():
    tools = TOOL_REGISTRY.discover(owner_id='owner', order_read_granted=True)
    assert tools['submit_after_sales']['effect'] == 'write'
    assert tools['submit_after_sales']['retry_safe'] is False
    assert tools['get_order_details']['access_scope'] == 'owned_orders'
    assert {name: row['version'] for name, row in tools.items() if row['version'] != '1.0.0'} == {
        'analyze_orders': '2.2.0', 'search_orders': '1.4.0', 'search_catalog': '2.0.0', 'verify_product_requirements': '2.0.0',
        'get_product_evidence': '1.3.0', 'get_price_history': '1.1.0', 'get_order_details': '1.1.0',
        'read_product_field': '1.1.0', 'get_products': '2.0.0', 'check_after_sales': '1.3.0',
        'draft_after_sales': '2.1.0', 'submit_after_sales': '2.1.0',
        'get_after_sales_request': '2.0.0', 'list_after_sales_requests': '2.0.0', 'list_store_arrivals': '1.1.0'}


@pytest.mark.parametrize('name', sorted(PRIVATE_TOOLS))
def test_direct_executor_cannot_bypass_discovery_permission_gate(name):
    class ForbiddenBackend:
        def __getattr__(self, key):
            pytest.fail('Unauthorized execution must not touch business backend')
    access = AccessContext('owner', datetime(2026, 11, 17, tzinfo=timezone.utc), ZoneInfo('UTC'), False)
    agent = Agent(SimpleNamespace(paths={}), ForbiddenBackend(), access, after_sales=ForbiddenBackend())
    assert agent._execute(name, {}) == {'status': 'forbidden'}
    assert agent._execute('unregistered_tool', {}) == {'status': 'invalid_arguments'}


def test_shopping_argument_rules_still_validate_relative_dates_after_extraction():
    assert valid_args('search_orders', {'period': 'previous_calendar_month'})
    assert not valid_args('search_orders', {'period': 'previous_calendar_month', 'start': '2026-01-01'})
    assert valid_args('search_orders', {'period': {'month': 10, 'part': 'late'}})
    assert valid_args('analyze_orders', {'analysis': 'purchase_summary', 'period': {'month': 10}})
    for period in ({'month': 13}, {'month': True}, {'month': 1, 'year': 2025}, {'month': 5, 'part': 'last'}):
        assert not valid_args('search_orders', {'period': period})
    assert not valid_args('search_orders', {'period': {'month': 10}, 'end': '2025-11-01'})
    assert valid_args('search_orders', {'date_basis': 'delivered_at'})
    assert not valid_args('search_orders', {'date_basis': 'arrival'})
    assert not valid_args('analyze_orders', {'analysis': 'purchase_summary', 'date_basis': 'delivered_at'})
