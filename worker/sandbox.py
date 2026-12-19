"""
Sandbox di Esecuzione Locale — Data Factory OS
Modulo isolato per l'esecuzione protetta di snippet Python generati dall'LLM.
"""

import ast
import os
import re
import sys
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ExecutionResult:
    """
    Rappresenta l'esito dell'esecuzione computazionale.
    Immutabile (frozen=True) per garantire consistenza referenziale nei log decisionali.
    """
    success: bool
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


class CodeSandbox:
    """
    Gestisce l'esecuzione di codice Python in un processo separato.

    #     L'esecuzione avviene tramite 'subprocess' anziché 'exec()' o 'eval()' nel processo
    principale. Questo isola totalmente lo spazio dei nomi (namespace), previene contaminazioni
    dello stato globale dell'interprete, e consente la terminazione forzata (kill) in caso
    di loop infiniti o crash irreversibili (es. segmentation fault o memory leak in C-extensions).
    """

    def __init__(
        self,
        default_timeout: int = 15,
        max_output_chars: int = 1500,
        scratch_dir: Optional[Path] = None
    ):
        # 15s è sufficiente per aggregazioni tabulari fino a ~1M di righe in memoria.
        # Un timeout più lungo esporrebbe il sistema a stalli operativi in caso di codice inefficiente.
        self.default_timeout = default_timeout
        # TOKEN-THRIFTINESS: Limitare l'output a 1.500 caratteri impedisce all'LLM di stampare
        # interi DataFrame grezzi saturando la finestra di contesto con token a valore nullo.
        self.max_output_chars = max_output_chars
        # CONFINAMENTO SCRATCH DIRECTORY:
        # Isola i file temporanei e l'eventuale I/O relativo in una cartella protetta del workspace.
        self.scratch_dir = Path(scratch_dir) if scratch_dir else (Path.cwd() / "scratch" / "sandbox")
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_code_security(code: str) -> Optional[str]:
        """
        Valida staticamente lo snippet (AST + Regex) contro rischi OWASP LLM06 / LLM08.
        Neutralizza tentativi di esfiltrazione token (.env) e distruzione filesystem.
        """
        # 1. Regex Guard: intercettazione ad alta velocità di riferimenti a file secret o comandi diretti
        if re.search(r"(?i)(\.env\b|load_dotenv|dotenv)", code):
            return "Tentativo di accesso a file .env o libreria dotenv non autorizzato (OWASP LLM06)."

        if re.search(r"\b(os\s*\.\s*(remove|unlink|rmdir|system|popen|spawn)|shutil\s*\.\s*(rmtree|move)|\.unlink\s*\(|\.rmdir\s*\()\b", code):
            return "Tentativo di cancellazione filesystem o esecuzione comandi di sistema non autorizzato (OWASP LLM08)."

        # 2. AST Guard: analisi dell'albero sintattico per bloccare chiamate o importazioni offuscate
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # Sintassi non valida: delegata all'interprete subprocess per generare il SyntaxError standard
            return None

        blocked_modules = {
            "dotenv", "subprocess", "importlib", "ctypes", "socket",
            "urllib", "http", "httpx", "requests", "builtins", "pty", "shlex", "multiprocessing",
        }
        os_aliases = {"os"}
        shutil_aliases = {"shutil"}
        blocked_aliases = set(blocked_modules)

        # Prima passata per raccogliere eventuali alias di moduli (es. import os as o)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".", 1)[0]
                    bound_name = alias.asname or top_mod
                    if top_mod in blocked_modules:
                        return f"Importazione del modulo {alias.name} bloccata."
                    if top_mod == "os":
                        os_aliases.add(bound_name)
                    elif top_mod == "shutil":
                        shutil_aliases.add(bound_name)
            elif isinstance(node, ast.ImportFrom):
                top_mod = (node.module or "").split(".", 1)[0]
                if top_mod in blocked_modules:
                    return f"Importazione dal modulo {node.module} bloccata."
                if top_mod in ("os", "shutil", "pathlib"):
                    for alias in node.names:
                        if alias.name in (
                            "remove", "unlink", "rmdir", "rmtree", "system", "popen",
                            "spawn", "environ", "walk", "scandir", "listdir",
                            "rename", "replace", "chmod", "chown", "truncate",
                        ):
                            return f"Importazione della funzione distruttiva {alias.name} bloccata."

        for node in ast.walk(tree):
            # Controllo stringhe letterali per percorsi proibiti
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val_lower = node.value.lower()
                if ".env" in val_lower or "dotenv" in val_lower:
                    return "Rilevata stringa letterale riferita a configurazioni .env o credenziali."

            if isinstance(node, ast.Attribute) and node.attr in (
                "__subclasses__", "__bases__", "__mro__", "__globals__", "__builtins__", "__code__", "__import__"
            ):
                return f"Accesso a metadati interni Python non consentito: {node.attr}"

            # Controllo chiamate di funzione pericolose o riflessioni dinamiche
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in (
                    "getattr", "setattr", "delattr", "__import__", "eval", "exec",
                    "compile", "globals", "locals", "vars", "breakpoint",
                ):
                    return f"Invocazione dinamica non consentita: {node.func.id}()"
                if isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    if isinstance(node.func.value, ast.Name):
                        caller = node.func.value.id
                        if caller in os_aliases and attr in (
                            "remove", "unlink", "rmdir", "system", "popen", "spawn",
                            "execl", "execle", "execlp", "execv", "execve", "execvp",
                            "fork", "kill", "listdir", "scandir", "walk",
                            "rename", "replace", "chmod", "chown", "truncate",
                        ):
                            return f"Operazione di sistema/cancellazione non consentita: os.{attr}"
                        if caller in shutil_aliases and attr in ("rmtree", "move", "copy", "copy2", "copyfile", "chown"):
                            return f"Operazione filesystem distruttiva non consentita: shutil.{attr}"
                        if caller in blocked_aliases:
                            return f"Invocazione diretta del modulo {caller} non consentita."
                    if attr in ("unlink", "rmdir"):
                        return f"Invocazione distruttiva .{attr}() non consentita."

        return None

    @staticmethod
    def _get_safe_env() -> Dict[str, str]:
        """
        Sanitizza os.environ conformemente a OWASP LLM06 (Sensitive Information Disclosure).
        Rimuove qualsiasi variabile contenente token, chiavi API o credenziali prima del Popen.
        """
        sensitive_keywords = ("KEY", "TOKEN", "SECRET", "AUTH", "PASSW", "CREDENTIAL", "PRIVATE")
        safe_env = {}
        for k, v in os.environ.items():
            if not any(kw in k.upper() for kw in sensitive_keywords):
                safe_env[k] = v
        safe_env["PYTHONIOENCODING"] = "utf-8"
        safe_env["PYTHONUNBUFFERED"] = "1"
        return safe_env

    def execute(self, code: str, timeout: Optional[int] = None, cwd: Optional[Path] = None) -> ExecutionResult:
        """
        Esegue lo snippet di codice in un subprocess isolato e restituisce il risultato.
        """
        # VALIDAZIONE SICUREZZA (OWASP LLM06 / LLM08):
        security_violation = self._validate_code_security(code)
        if security_violation:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"SecurityError: Violazione policy di sicurezza (OWASP LLM06/08): {security_violation}",
                returncode=1,
                timed_out=False
            )

        timeout_limit = timeout or self.default_timeout
        work_dir = Path(cwd) if cwd else self.scratch_dir
        work_dir.mkdir(parents=True, exist_ok=True)

        # Stream execution in-memory via stdin (sys.executable -u -)
        # Elimina l'I/O disk overhead e previene lock concorrenti su file temporanei
        cmd = [sys.executable, "-u", "-"]
        safe_env = self._get_safe_env()

        popen_kwargs: Dict[str, Any] = {}
        if sys.platform != "win32":
            # Limita la memoria virtuale del sottoprocesso sandbox a 2 GB su container Linux
            def _apply_posix_limits() -> None:
                import resource
                mem_limit = 2 * 1024 * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_limit, mem_limit))

            popen_kwargs["preexec_fn"] = _apply_posix_limits

        try:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(work_dir),
                env=safe_env,
                text=True,
                encoding="utf-8",
                errors="replace",
                **popen_kwargs,
            )

            try:
                stdout, stderr = process.communicate(input=code, timeout=timeout_limit)
                timed_out = False
                returncode = process.returncode
            except subprocess.TimeoutExpired:
                # Terminazione forzata immediata del processo per rilasciare CPU e memoria.
                process.kill()
                stdout, stderr = process.communicate()
                timed_out = True
                returncode = -1
                stderr = f"TimeoutError: L'esecuzione ha superato il limite consentito di {timeout_limit} secondi."

            # Troncamento simmetrico degli output per preservare il budget di token
            stdout_clean = self._truncate(stdout.strip())
            stderr_clean = self._truncate(stderr.strip())

            success = (returncode == 0 and not timed_out)

            return ExecutionResult(
                success=success,
                stdout=stdout_clean,
                stderr=stderr_clean,
                returncode=returncode,
                timed_out=timed_out
            )
        except Exception as proc_err:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"RuntimeError: Impossibile avviare il processo sandbox: {proc_err}",
                returncode=1,
                timed_out=False
            )

    def _truncate(self, text: str) -> str:
        """Tronca il testo se supera la soglia massima di caratteri."""
        if len(text) <= self.max_output_chars:
            return text
        omitted = len(text) - self.max_output_chars
        truncated = text[:self.max_output_chars]
        return f"{truncated}\n\n[... TRONCATO: Rimossi {omitted} caratteri per rispetto del budget token ...]"
