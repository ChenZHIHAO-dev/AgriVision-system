"""Reviewer identities accepted by every independent-review receipt check.

A receipt keeps the identifier of the reviewer who issued it. Which identifiers
count as an independent reviewer is decided here, once, for the API, the model
package and every script. This list only says whose receipts a check accepts; it
does not establish who reviewed anything.
"""
import os

REVIEWER_IDS_ENV = 'AGRIVISION_REVIEWER_IDS'
DEFAULT_REVIEWER_IDS = ('independent_gpt_6_1_sol',)


def parse_reviewer_ids(value):
    """Split a comma-separated list, dropping blanks and duplicates while keeping order."""
    ids = []
    for item in (value or '').split(','):
        item = item.strip()
        if item and item not in ids:
            ids.append(item)
    return tuple(ids)


def accepted_reviewer_ids():
    """Return the configured reviewer identities, or the default list when none is set.

    Setting AGRIVISION_REVIEWER_IDS replaces the whole list; an identifier that is
    not listed is then rejected.
    """
    return parse_reviewer_ids(os.environ.get(REVIEWER_IDS_ENV)) or DEFAULT_REVIEWER_IDS


def has_accepted_reviewer(record):
    """Tell whether a review record names an accepted reviewer; the record is not changed."""
    return isinstance(record, dict) and record.get('reviewer') in accepted_reviewer_ids()
