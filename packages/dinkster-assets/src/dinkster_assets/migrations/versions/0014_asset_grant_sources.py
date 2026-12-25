"""Retain byte grant provenance independently of mount availability."""

import sqlalchemy as sa
from alembic import op

revision = "0014_asset_grant_sources"
down_revision = "0013_remove_retention_lists"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "asset_grant_sources",
        sa.Column("scope", sa.Text, primary_key=True),
        sa.Column("digest", sa.Text, primary_key=True),
        sa.Column("source", sa.Text, primary_key=True),
    )


def downgrade() -> None:
    op.drop_table("asset_grant_sources")
