"""
Unit Tests per worker.sandbox — Data Factory OS
Verifica isolamento, timeout, gestione errori e troncamento output.
"""

import unittest
import sys
from pathlib import Path

# Assicura che la root del progetto sia nel PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from worker.sandbox import CodeSandbox


class TestCodeSandbox(unittest.TestCase):

    def setUp(self):
        self.sandbox = CodeSandbox(default_timeout=3, max_output_chars=200)

    def test_successful_execution(self):
        code = "print('Hello Data Factory')"
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout, "Hello Data Factory")
        self.assertEqual(res.stderr, "")
        self.assertFalse(res.timed_out)

    def test_pandas_computation(self):
        code = """
import pandas as pd
df = pd.DataFrame({'a': [10, 20, 30]})
print(f"SUM:{df['a'].sum()}")
"""
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        self.assertIn("SUM:60", res.stdout)

    def test_runtime_error_capture(self):
        code = "x = 1 / 0"
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("ZeroDivisionError", res.stderr)

    def test_syntax_error_capture(self):
        code = "def broken_func("
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("SyntaxError", res.stderr)

    def test_timeout_enforcement(self):
        # Verify timeout terminates infinite or blocking loops
        # entro il limite temporale configurato senza bloccare il runner principale.
        code = """
import time
while True:
    time.sleep(0.1)
"""
        res = self.sandbox.execute(code, timeout=1)
        self.assertFalse(res.success)
        self.assertTrue(res.timed_out)
        self.assertIn("TimeoutError", res.stderr)

    def test_output_truncation(self):
        # TOKEN-THRIFTINESS: L'output non deve superare max_output_chars
        code = "print('X' * 500)"
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        self.assertIn("[... TRONCATO:", res.stdout)

    def test_analyst_path_auto_healing(self):
        import re
        from pathlib import Path
        csv_abs_path = Path("C:/Users/analyst/OneDrive/Desktop/inbox/churn_predictions_dataset1.csv")

        def _fix_csv_path(match):
            p_str = match.group(1).replace('\\\\', '/').replace('\\', '/')
            if not Path(p_str).exists() and (csv_abs_path.name.lower() in p_str.lower() or not Path(p_str).suffix or "desktop" in p_str.lower() or "onedrive" in p_str.lower()):
                return f"pd.read_csv(r'{csv_abs_path.as_posix()}'"
            return match.group(0)

        code_hallucinated = "df = pd.read_csv('C:/Users/analyst/OneOneDrive/Desktop/inbox/churn_predictions_dataset1.csv')"
        code_fixed = re.sub(r"pd\.read_csv\(\s*['\"]([^'\"]+)['\"]", _fix_csv_path, code_hallucinated)
        self.assertNotIn("OneOneDrive", code_fixed)
        self.assertIn("churn_predictions_dataset1.csv", code_fixed)

    def test_analyst_dataframe_auto_injection(self):
        import re
        from pathlib import Path
        csv_abs_path = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"


        raw_code = "print(f'NUM_ROWS: {len(df)}')"
        if re.search(r'\bdf\b', raw_code) and "read_csv" not in raw_code:
            processed_code = f"import pandas as pd\ndf = pd.read_csv(r'{csv_abs_path.as_posix()}')\n" + raw_code
        else:
            processed_code = raw_code

        res = self.sandbox.execute(processed_code)
        self.assertTrue(res.success)
        self.assertIn("NUM_ROWS:", res.stdout)

    def test_env_secret_neutralization(self):
        # OWASP LLM06: Verifica che chiavi API e secret vengano espunti dal subprocess
        import os
        os.environ["MISTRAL_API_KEY"] = "fake-secret-key-123"
        os.environ["TEST_SECRET_TOKEN"] = "sensitive-token-abc"
        os.environ["DB_PASSWORD"] = "supersecretpass"

        try:
            code = """
import os
print("KEY:" + str(os.getenv("MISTRAL_API_KEY")))
print("TOKEN:" + str(os.getenv("TEST_SECRET_TOKEN")))
print("PASS:" + str(os.getenv("DB_PASSWORD")))
"""
            res = self.sandbox.execute(code)
            self.assertTrue(res.success)
            self.assertIn("KEY:None", res.stdout)
            self.assertIn("TOKEN:None", res.stdout)
            self.assertIn("PASS:None", res.stdout)
            self.assertNotIn("fake-secret-key-123", res.stdout)
        finally:
            os.environ.pop("MISTRAL_API_KEY", None)
            os.environ.pop("TEST_SECRET_TOKEN", None)
            os.environ.pop("DB_PASSWORD", None)

    def test_security_block_env_access(self):
        # OWASP LLM06: Verifica intercettazione tentativi di lettura file .env
        code = 'with open(".env") as f:\n    content = f.read()'
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertIn("SecurityError", res.stderr)
        self.assertIn("OWASP LLM06", res.stderr)

    def test_security_block_file_deletion_os_remove(self):
        # OWASP LLM08: Verifica blocco cancellazione file con os.remove
        code = 'import os\nos.remove("dummy.csv")'
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertIn("SecurityError", res.stderr)
        self.assertIn("OWASP LLM08", res.stderr)

    def test_security_block_file_deletion_pathlib_unlink(self):
        # OWASP LLM08: Verifica blocco cancellazione filesystem con Path.unlink
        code = 'from pathlib import Path\nPath("target.csv").unlink()'
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertIn("SecurityError", res.stderr)

    def test_security_block_shutil_rmtree(self):
        # OWASP LLM08: Verifica blocco rimozione ricorsiva cartelle con shutil.rmtree
        code = 'import shutil\nshutil.rmtree("data_folder")'
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertIn("SecurityError", res.stderr)

    def test_security_block_subprocess_execution(self):
        # OWASP LLM08: Verifica blocco invocazione comandi di shell / subprocess
        code = 'import subprocess\nsubprocess.run(["cmd.exe", "/c", "dir"])'
        res = self.sandbox.execute(code)
        self.assertFalse(res.success)
        self.assertIn("SecurityError", res.stderr)

    def test_list_remove_not_falsely_flagged(self):
        # Falsi positivi: list.remove() deve funzionare regolarmente
        code = """
items = [10, 20, 30]
items.remove(20)
print(f"REMAINING:{items}")
"""
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        self.assertIn("REMAINING:[10, 30]", res.stdout)

    def test_scratch_directory_confinement(self):
        # Confinamento scratch directory
        self.assertTrue(self.sandbox.scratch_dir.exists())
        self.assertTrue(self.sandbox.scratch_dir.is_dir())
        code = """
with open("test_scratch_marker.txt", "w", encoding="utf-8") as f:
    f.write("confinded_ok")
"""
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        marker_path = self.sandbox.scratch_dir / "test_scratch_marker.txt"
        self.assertTrue(marker_path.exists())
        try:
            marker_path.unlink()
        except OSError:
            pass


    def test_stdin_stream_no_temp_files(self):
        # Verify execution occurs via stdin stream
        # senza lasciare file sandbox_script_*.py sul disco
        code = "print('STREAM_OK')"
        res = self.sandbox.execute(code)
        self.assertTrue(res.success)
        self.assertEqual(res.stdout, "STREAM_OK")

        temp_scripts = list(self.sandbox.scratch_dir.glob("sandbox_script_*.py"))
        self.assertEqual(len(temp_scripts), 0, "Non devono essere creati file temporanei sandbox_script_*.py su disco.")


if __name__ == "__main__":
    unittest.main()
