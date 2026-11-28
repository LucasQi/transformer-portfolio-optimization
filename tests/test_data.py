from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from portfolio import read_returns
from prepare_data import archived_table, wrds_returns


class DataTests(TestCase):
    def test_archive_reads_only_selected_table_and_checks_digest(self):
        marker = "Average Value Weighted Returns -- Daily"
        lines = [marker, ",A,B", "20190102,1.5,-99.99", "20190103,-2,3", "",
                 "Average Equal Weighted Returns -- Daily", ",A,B", "20190102,10,20", ""]
        payload = BytesIO()
        with ZipFile(payload, "w") as archive:
            archive.writestr("assets.csv", "\n".join(lines))
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            archive = cache / "sample.zip"
            archive.write_bytes(payload.getvalue())
            spec = (archive.name, sha256(payload.getvalue()).hexdigest())
            frame = archived_table(spec, cache, marker)
            np.testing.assert_allclose(frame.to_numpy(), [[.015, np.nan], [-.02, .03]])
            archive.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archived_table(spec, cache, marker)

    def test_wrds_preserves_requested_calendar_and_universe(self):
        dates = pd.date_range("2021-01-04", periods=2, name="date")
        rows = pd.DataFrame({"date": [dates[0], dates[1], dates[0]], "permno": [10, 10, 20], "ret": [.1, .2, .3]})
        connection = Mock()
        connection.raw_sql.return_value = rows
        fake_wrds = Mock()
        fake_wrds.Connection.return_value = connection
        with patch.dict("sys.modules", wrds=fake_wrds):
            panel = wrds_returns([20, 10], dates)
        np.testing.assert_allclose(panel.to_numpy(), [[.3, .1], [np.nan, .2]])
        self.assertEqual(connection.raw_sql.call_args.kwargs["params"]["ids"], (20, 10))
        connection.close.assert_called_once()

    def test_reader_rejects_duplicate_dates_headers_and_missing_returns(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            for text in [
                "date,rf,A,B\n2023-01-03,0,.1,.2\n2023-01-03,0,.1,.2",
                "date,rf,A,A\n2023-01-03,0,.1,.2",
                "date,rf,A,B\n2023-01-03,0,.1,",
            ]:
                with self.subTest(text=text):
                    source.write_text(text)
                    with self.assertRaises(ValueError):
                        read_returns(source)
