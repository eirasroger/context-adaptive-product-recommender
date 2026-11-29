"""a set copied from another with gaps added names its original, so the two share a fold

Revision ID: c3e8a1f04b27
Revises: b7c41e2d9a03
Create Date: 2026-11-29 12:00:00.000000
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c3e8a1f04b27"
down_revision: Union[str, Sequence[str], None] = "b7c41e2d9a03"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("comparison_set", schema=None) as batch_op:
        batch_op.add_column(sa.Column("twin_of", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("comparison_set", schema=None) as batch_op:
        batch_op.drop_column("twin_of")
