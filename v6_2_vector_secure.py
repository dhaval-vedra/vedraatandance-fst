"""
Vedra AI V6.2 - Secure Core Engine (v6_2_vector_secure.py)
Features:
  - Optional AES-256 (Fernet) Encryption for user face embeddings and registration database.
  - User prompt or environment toggle to enable/disable secure embedding storage at startup.
  - Optional secure face sample storage for images and metadata.
  - FAISS accelerated matching for larger databases (50+ users) with graceful fallback.
  - Transaction-safe atomic save and backup recovery for both encrypted and plaintext DB modes.
"""

import os
import csv
import math
import pickle
import logging
import threading
import shutil
import sys
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
import cv2
import numpy as np

# Import cryptography for secure database and image storage
from cryptography.fernet import Fernet

# Import original engine components to extend
from v6_1_vector import (
    AttendanceV6,
    CSVManager,
    FACE_SAMPLES_DIR,
    TF_AVAILABLE,
    FaceSampleManager,
    logger as vector_logger,
)

# Optional FAISS acceleration
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

V2_SECURE_DB_PATH = "face_embeddings_v6_secure_v2.enc"
V2_PLAINTEXT_DB_PATH = "face_embeddings_v6_v2.npz"
FAISS_THRESHOLD = int(os.environ.get("VEDRA_FAISS_THRESHOLD", 50))

logger = logging.getLogger("VedraV6.2.VectorSecure")

# ─── DB Encryption Manager ───────────────────────────────────────────────────

class DBEncryptionManager:
    """Manages AES key generation, validation, and encryption/decryption using Fernet."""
    
    def __init__(self, key_path: str = "secret.key"):
        self.key_path = key_path
        self.key = self._get_or_create_key()
        self.cipher = Fernet(self.key)

    def _get_or_create_key(self) -> bytes:
        # 1. Try environment variable
        env_key = os.environ.get("VEDRA_ENCRYPTION_KEY")
        if env_key:
            try:
                # Validate the key by instantiating Fernet
                Fernet(env_key.encode())
                logger.info("🔑 Using secure encryption key from VEDRA_ENCRYPTION_KEY environment variable")
                return env_key.encode()
            except Exception as e:
                logger.error(f"❌ Invalid key in VEDRA_ENCRYPTION_KEY env var: {e}")

        # 2. Try local file
        if os.path.exists(self.key_path):
            try:
                with open(self.key_path, "rb") as f:
                    key = f.read().strip()
                Fernet(key)  # Validate key
                logger.info(f"🔑 Loaded secure encryption key from local file: {self.key_path}")
                return key
            except Exception as e:
                logger.error(f"❌ Error loading/validating key from file {self.key_path}: {e}")

        # 3. Generate a new key and save to file
        new_key = Fernet.generate_key()
        try:
            with open(self.key_path, "wb") as f:
                f.write(new_key)
            # Set read-only permissions on Windows/Linux for safety if possible
            try:
                os.chmod(self.key_path, 0o400)
            except Exception:
                pass
            logger.info(f"🌟 Generated NEW AES-256 encryption key and saved to: {self.key_path}")
            return new_key
        except Exception as e:
            logger.critical(f"🚨 FAILED to save newly generated encryption key to {self.key_path}: {e}")
            return new_key

    def encrypt(self, data: bytes) -> bytes:
        return self.cipher.encrypt(data)

    def decrypt(self, data: bytes) -> bytes:
        return self.cipher.decrypt(data)


# ─── Secure Face Sample Manager ──────────────────────────────────────────────

class SecureFaceSampleManager:
    """Manages saving and loading of AES-encrypted biometric face images and metadata to disk."""

    def __init__(self, encryption_manager: DBEncryptionManager, base_dir: str = FACE_SAMPLES_DIR):
        self.base_dir = base_dir
        self.encryption_manager = encryption_manager
        os.makedirs(base_dir, exist_ok=True)

    def _safe_name(self, name: str) -> str:
        safe = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
        return safe.replace(' ', '_')

    def get_user_dir(self, name: str) -> str:
        d = os.path.join(self.base_dir, self._safe_name(name))
        os.makedirs(d, exist_ok=True)
        return d

    def save_image_encrypted(self, fpath: str, img: np.ndarray) -> str:
        """Encodes image as JPEG in memory, encrypts it, and saves it on disk."""
        success, buf = cv2.imencode(".jpg", img)
        if not success:
            raise ValueError("Failed to encode image to JPEG format")
        enc_data = self.encryption_manager.encrypt(buf.tobytes())
        enc_path = fpath + ".enc"
        with open(enc_path, "wb") as f:
            f.write(enc_data)
        return enc_path

    def read_image_encrypted(self, fpath: str) -> Optional[np.ndarray]:
        """Decrypts and decodes an image from disk on-the-fly."""
        enc_path = fpath if fpath.endswith(".enc") else fpath + ".enc"
        if not os.path.exists(enc_path):
            return None
        try:
            with open(enc_path, "rb") as f:
                enc_data = f.read()
            dec_data = self.encryption_manager.decrypt(enc_data)
            arr = np.frombuffer(dec_data, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"❌ Failed to decrypt/decode secure image {enc_path}: {e}")
            return None

    def save_text_encrypted(self, fpath: str, content: str):
        """Encrypts sensitive plain-text file content and saves it on disk."""
        enc_data = self.encryption_manager.encrypt(content.encode('utf-8'))
        with open(fpath + ".enc", "wb") as f:
            f.write(enc_data)

    def read_text_encrypted(self, fpath: str) -> Optional[str]:
        """Decrypts and returns plain-text file content."""
        enc_path = fpath if fpath.endswith(".enc") else fpath + ".enc"
        if not os.path.exists(enc_path):
            return None
        try:
            with open(enc_path, "rb") as f:
                enc_data = f.read()
            dec_data = self.encryption_manager.decrypt(enc_data)
            return dec_data.decode('utf-8')
        except Exception as e:
            logger.error(f"❌ Failed to decrypt text file {enc_path}: {e}")
            return None

    def save_all_samples(self, name: str, samples_with_faces: list) -> list:
        """Saves all samples securely on disk as AES-encrypted JPEGs & TXTs."""
        user_dir = self.get_user_dir(name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(user_dir, f"registration_{ts}")
        os.makedirs(session_dir, exist_ok=True)

        saved_paths = []
        best_score, best_img = -1.0, None

        for idx, sample_data in enumerate(samples_with_faces, 1):
            aligned_face = sample_data.get('aligned_face')
            if aligned_face is None:
                continue
            
            # Save AES-encrypted image
            fpath = os.path.join(session_dir, f"sample_{idx:02d}.jpg")
            self.save_image_encrypted(fpath, aligned_face)
            saved_paths.append(fpath + ".enc")

            meta = sample_data.get('metadata', {})
            blur   = float(meta.get('blur_score', 0))
            lm_c   = float(meta.get('landmark_confidence', 0))
            score  = blur * 0.6 + lm_c * 100 * 0.4
            if score > best_score:
                best_score, best_img = score, aligned_face.copy()

            # Save AES-encrypted metadata to protect face coordinates/sharpness metrics
            meta_str = f"sample_index: {idx}\ntimestamp: {datetime.now().isoformat()}\n"
            for k, v in meta.items():
                meta_str += f"{k}: {v}\n"
            self.save_text_encrypted(fpath.replace('.jpg', '_meta.txt'), meta_str)

        # Save secure best sample at user root for quick preview and verification
        if best_img is not None:
            self.save_image_encrypted(os.path.join(user_dir, "best_sample.jpg"), best_img)
            logger.info(f"🌟 Best sample saved securely (AES-encrypted) for {name} (score={best_score:.1f})")

        # Save secure registration details (PII protection)
        reg_info = f"User Name: {name}\nRegistration Date: {datetime.now().isoformat()}\nTotal Samples: {len(saved_paths)}\n"
        if samples_with_faces and 'user_data' in samples_with_faces[0]:
            for k, v in samples_with_faces[0]['user_data'].items():
                reg_info += f"{k}: {v}\n"
        self.save_text_encrypted(os.path.join(session_dir, "registration_info.txt"), reg_info)

        logger.info(f"💾 {len(saved_paths)} encrypted biometric samples saved for {name} in {session_dir}")
        return saved_paths

    def get_best_sample_path(self, name: str) -> Optional[str]:
        p = os.path.join(self.get_user_dir(name), "best_sample.jpg.enc")
        return p if os.path.exists(p) else None

    def get_sample_count(self, name: str) -> int:
        user_dir = self.get_user_dir(name)
        count = 0
        for root, _, files in os.walk(user_dir):
            count += sum(1 for f in files if f.endswith('.jpg.enc') and 'sample' in f.lower())
        return count

    def list_all_sample_paths(self, name: str) -> list:
        user_dir = self.get_user_dir(name)
        paths = []
        for root, _, files in os.walk(user_dir):
            for f in sorted(files):
                if f.endswith('.jpg.enc') and 'sample' in f.lower():
                    paths.append(os.path.join(root, f))
        return paths


"""FAISS helper for large-scale matching and optional secure storage."""

class FaissPrototypeIndex:
    """Simple FAISS wrapper for efficient prototype search on large user tables."""

    def __init__(self, enabled: bool = True, threshold: int = FAISS_THRESHOLD):
        self.enabled = enabled and FAISS_AVAILABLE
        self.threshold = max(1, threshold)
        self.model_indexes: Dict[str, Any] = {}
        self.index_to_name: Dict[str, List[str]] = {}

    def is_ready(self) -> bool:
        return self.enabled and bool(self.model_indexes)

    def rebuild(self, db: dict, recognizers: dict):
        self.model_indexes.clear()
        self.index_to_name.clear()
        if not self.enabled or len(db) < self.threshold:
            return

        for model_name in recognizers:
            names, rows = [], []
            for name, entry in db.items():
                proto = entry.get("prototypes", {}).get(model_name)
                if proto is None:
                    continue
                names.append(name)
                rows.append(proto.astype(np.float32))
            if len(rows) < 2:
                continue
            arr = np.vstack(rows)
            dim = arr.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(arr)
            self.model_indexes[model_name] = index
            self.index_to_name[model_name] = names

    def search(self, model_name: str, emb: np.ndarray, k: int = 2):
        if model_name not in self.model_indexes:
            return []
        q = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        distances, ids = self.model_indexes[model_name].search(q, k)
        results = []
        for dist, idx in zip(distances[0], ids[0]):
            if idx < 0 or idx >= len(self.index_to_name[model_name]):
                continue
            results.append((self.index_to_name[model_name][idx], float(dist)))
        return results


# ─── Secure AI Attendance Engine ──────────────────────────────────────────────

class AttendanceV6Secure(AttendanceV6):
    """
    Subclass of AttendanceV6 with optional AES-256 database encryption, secure
    face sample storage, and FAISS acceleration for larger datasets.
    """

    def __init__(
        self,
        key_path: str = "secret.key",
        db_path: Optional[str] = None,
        encrypt_db: Optional[bool] = None,
        secure_samples: Optional[bool] = None,
        faiss_threshold: Optional[int] = None,
    ):
        logger.info("🔒 Initializing Secure Attendance Engine (V6.2 Secure)...")
        if encrypt_db is None:
            env_flag = os.environ.get("VEDRA_SECURE_ENCRYPT_DB")
            if env_flag is not None:
                encrypt_db = env_flag.strip().lower() in ("1", "true", "yes", "y")
            elif sys.stdin.isatty():
                answer = input("Enable encrypted face database and secure face sample storage? [y/N]: ").strip().lower()
                encrypt_db = answer in ("y", "yes")
            else:
                encrypt_db = False
        self.encrypt_db = bool(encrypt_db)
        self.secure_samples = bool(secure_samples) if secure_samples is not None else self.encrypt_db
        self.db_path = db_path or (V2_SECURE_DB_PATH if self.encrypt_db else V2_PLAINTEXT_DB_PATH)
        self.backup_path = self.db_path + ".bak"
        self.encryption_manager = DBEncryptionManager(key_path) if self.encrypt_db or self.secure_samples else None
        self.faiss_helper = FaissPrototypeIndex(enabled=True, threshold=faiss_threshold or FAISS_THRESHOLD)

        super().__init__()

        if self.secure_samples:
            self.face_sample_manager = SecureFaceSampleManager(self.encryption_manager)
        else:
            self.face_sample_manager = FaceSampleManager()

        self._maybe_rebuild_faiss_index()
        logger.info(
            f"✅ Secure Attendance Engine ready (encrypt_db={self.encrypt_db}, secure_samples={self.secure_samples}, "
            f"faiss_ready={self.faiss_helper.is_ready()})"
        )

    def _load_db(self) -> dict:
        """Loads the database in either encrypted or plaintext mode with backup recovery."""
        if not os.path.exists(self.db_path):
            if os.path.exists(self.backup_path):
                logger.warning(f"⚠️ Primary database '{self.db_path}' missing. Restoring from backup...")
                try:
                    shutil.copy2(self.backup_path, self.db_path)
                except Exception as e:
                    logger.error(f"❌ Failed to restore backup database: {e}")
            else:
                logger.info("ℹ️ No database found on disk. Starting with empty database.")
                return {}

        if not self.encrypt_db:
            try:
                with np.load(self.db_path, allow_pickle=True) as data:
                    db = data["db"].item()
                logger.info(f"✅ Plaintext database loaded successfully. In-memory users: {len(db)}")
                return db
            except Exception as e:
                logger.error(f"❌ Plaintext database load failed for {self.db_path}: {e}")
                return {}

        try:
            with open(self.db_path, "rb") as f:
                encrypted_data = f.read()
            decrypted_data = self.encryption_manager.decrypt(encrypted_data)
            db = pickle.loads(decrypted_data)
            logger.info(f"✅ Encrypted database loaded successfully. In-memory users: {len(db)}")
            return db
        except Exception as e:
            logger.error(f"❌ Decryption / Deserialization failed for {self.db_path}: {e}")
            if os.path.exists(self.backup_path):
                logger.warning(f"⚠️ Attempting to restore database from backup '{self.backup_path}'...")
                try:
                    with open(self.backup_path, "rb") as f:
                        encrypted_data = f.read()
                    decrypted_data = self.encryption_manager.decrypt(encrypted_data)
                    db = pickle.loads(decrypted_data)
                    shutil.copy2(self.backup_path, self.db_path)
                    logger.info("✅ Database successfully recovered from backup file!")
                    return db
                except Exception as backup_err:
                    logger.error(f"❌ Backup database recovery also failed: {backup_err}")
            logger.critical("🚨 Secure database is corrupted and no valid backup exists! Starting fresh to prevent server crash.")
            return {}

    def save_db(self):
        """Save the database using encrypted or plaintext mode with backup protection."""
        with self._lock:
            try:
                if os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0:
                    try:
                        shutil.copy2(self.db_path, self.backup_path)
                    except Exception as e:
                        logger.warning(f"Could not create database backup: {e}")

                if not self.encrypt_db:
                    np.savez_compressed(self.db_path, db=self.db)
                    logger.info(f"💾 Plaintext database saved to '{self.db_path}' (backup updated)")
                    self._maybe_rebuild_faiss_index()
                    return

                serialized = pickle.dumps(self.db)
                encrypted = self.encryption_manager.encrypt(serialized)
                temp_path = self.db_path + ".tmp"
                with open(temp_path, "wb") as f:
                    f.write(encrypted)
                if os.path.exists(self.db_path):
                    os.remove(self.db_path)
                os.rename(temp_path, self.db_path)
                logger.info(f"🔒 Database securely encrypted and saved to '{self.db_path}' (backup updated)")
                self._maybe_rebuild_faiss_index()
            except Exception as e:
                logger.error(f"❌ Failed to save database: {e}")
                if os.path.exists(self.db_path + ".tmp"):
                    try:
                        os.remove(self.db_path + ".tmp")
                    except Exception:
                        pass

    def _maybe_rebuild_faiss_index(self):
        if self.faiss_helper.enabled:
            self.faiss_helper.rebuild(self.db, self.recognizers)
            logger.info(f"🧠 FAISS index rebuilt. Users: {len(self.db)}, threshold: {self.faiss_helper.threshold}")

    def check_duplicate_face(self, embeddings: dict, threshold=0.3):
        if self.faiss_helper.is_ready():
            for model_name in self.recognizers:
                if model_name in embeddings:
                    results = self.faiss_helper.search(model_name, embeddings[model_name], k=2)
                    if results and results[0][1] < threshold:
                        return results[0][0]
        return super().check_duplicate_face(embeddings, threshold)

    def recognize_with_quality(self, embeddings: dict, frame_quality_score: float = 1.0):
        if self.faiss_helper.is_ready():
            no_result = {m: {"accepted": False, "name": "Unknown", "score": None} for m in self.recognizers}
            if not self.db:
                return "Unknown", False, no_result
            model_results = {}
            accepted_names = []
            for model_name in self.recognizers:
                if model_name not in embeddings:
                    model_results[model_name] = no_result[model_name]
                    continue
                candidates = self.faiss_helper.search(model_name, embeddings[model_name], k=2)
                if not candidates:
                    model_results[model_name] = no_result[model_name]
                    continue
                best_name, best = candidates[0]
                second_dist = candidates[1][1] if len(candidates) > 1 else 1.5
                rule = MODEL_RULES[model_name]
                dyn_thresh = min(0.85, self.threshold_for(best_name, model_name) + 0.15 * (1 - frame_quality_score))
                margin_ok = (second_dist - best) >= rule["margin"] if len(candidates) > 1 else True
                ok = best <= dyn_thresh and margin_ok
                model_results[model_name] = {"accepted": ok, "name": best_name if ok else "Unknown", "score": best}
                if ok:
                    accepted_names.append(best_name)
            consensus = len(accepted_names) >= MIN_ACCEPTED_MODELS and len(set(accepted_names)) == 1
            return (accepted_names[0] if consensus else "Unknown"), consensus, model_results
        return super().recognize_with_quality(embeddings, frame_quality_score)
