"""PostgreSQL tools exposed over the MCP stdio transport."""

import json
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.fastmcp import FastMCP
from psycopg import AsyncConnection
from psycopg.rows import dict_row

mcp = FastMCP("helpdesk-postgres")


@asynccontextmanager
async def connect() -> AsyncIterator[AsyncConnection[dict[str, Any]]]:
    async with await AsyncConnection.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row,
        connect_timeout=5,
    ) as connection:
        await connection.execute("SET LOCAL statement_timeout TO '5s'")
        yield connection


def valid_employee(emp_id: str) -> bool:
    return re.fullmatch(r"E[0-9]{3}", emp_id) is not None


@mcp.tool(structured_output=False)
async def get_employee_leave(emp_id: str) -> str:
    """Look up the remaining leave for one employee ID."""
    if not valid_employee(emp_id):
        return json.dumps({"error": "invalid_employee"})
    async with connect() as connection:
        cursor = await connection.execute(
            """
            SELECT emp_id, full_name, department, leave_days_left, manager_name
            FROM employees WHERE emp_id = %s
            """,
            (emp_id,),
        )
        row = await cursor.fetchone()
    return json.dumps(row if row else {"error": "employee_not_found"})


@mcp.tool(structured_output=False)
async def get_employee_profile(emp_id: str) -> str:
    """Look up the contact and department details for one employee ID."""
    if not valid_employee(emp_id):
        return json.dumps({"error": "invalid_employee"})
    async with connect() as connection:
        cursor = await connection.execute(
            """
            SELECT emp_id, full_name, department, role, email, phone, manager_name
            FROM employees WHERE emp_id = %s
            """,
            (emp_id,),
        )
        row = await cursor.fetchone()
    return json.dumps(row if row else {"error": "employee_not_found"})


@mcp.tool(structured_output=False)
async def create_ticket(emp_id: str, category: str, summary: str) -> str:
    """Open one support ticket for an existing employee and return its ID."""
    summary = summary.strip()
    if not valid_employee(emp_id) or category not in {"HR", "IT"} or not 1 <= len(summary) <= 500:
        return json.dumps({"error": "invalid_ticket"})
    async with connect() as connection:
        cursor = await connection.execute(
            """
            INSERT INTO tickets (emp_id, category, summary)
            SELECT emp_id, %s, %s FROM employees WHERE emp_id = %s
            RETURNING ticket_id, emp_id, category, status
            """,
            (category, summary, emp_id),
        )
        row = await cursor.fetchone()
    return json.dumps(row if row else {"error": "employee_not_found"})


if __name__ == "__main__":
    mcp.run(transport="stdio")
