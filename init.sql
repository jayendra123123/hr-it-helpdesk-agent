CREATE TABLE employees (
    emp_id text PRIMARY KEY CHECK (emp_id ~ '^E[0-9]{3}$'),
    full_name text NOT NULL,
    department text NOT NULL,
    role text NOT NULL,
    email text NOT NULL UNIQUE,
    phone text NOT NULL,
    leave_days_left integer NOT NULL CHECK (leave_days_left >= 0),
    manager_name text NOT NULL
);

CREATE TABLE tickets (
    ticket_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    emp_id text NOT NULL REFERENCES employees (emp_id),
    category text NOT NULL CHECK (category IN ('HR', 'IT')),
    summary text NOT NULL CHECK (char_length(summary) BETWEEN 1 AND 500),
    status text NOT NULL DEFAULT 'open',
    created_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO employees (emp_id, full_name, department, role, email, phone, leave_days_left, manager_name)
VALUES
    ('E101', 'Riya Patel', 'People Operations', 'HR Coordinator', 'riya.patel@example.com', '2025550147', 14, 'Asha Rao'),
    ('E102', 'Maya Shah', 'Engineering', 'QA Engineer', 'maya.shah@example.com', '2025550112', 8, 'Dev Kumar'),
    ('E103', 'Noah Menon', 'IT Operations', 'Support Specialist', 'noah.menon@example.com', '2025550183', 11, 'Lina Das');
