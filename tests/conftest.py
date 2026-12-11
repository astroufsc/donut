# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro <tribeiro@ufs.br>
# SPDX-License-Identifier: GPL-2.0-or-later

import pytest
from helpers import PARAMS


@pytest.fixture
def params():
    return dict(PARAMS)
