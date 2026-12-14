import os
import tensorflow as tf
import time
from vgg16classifier.entity.configaration_entities import PrepareCallbacksConfig
from pathlib import Path

class PrepareCallback:
    def __init__(self, config: PrepareCallbacksConfig):
        self.config = config

    def _create_ckpt_callbacks(self, phase: str):
        checkpoint_path = self.config.checkpoint_model_filepath
        phase_checkpoint_path = checkpoint_path.with_name(
            f"{checkpoint_path.stem}_{phase}{checkpoint_path.suffix}"
        )
        return tf.keras.callbacks.ModelCheckpoint(
            filepath=str(phase_checkpoint_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        )

    def get_tb_ckpt_callbacks(self, phase: str):
        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
        tb_running_log_dir = os.path.join(
            self.config.tensorboard_root_log_dir,
            f"tb_logs_{phase}_{timestamp}",
        )
        is_head = phase == "head"
        return [
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.TensorBoard(log_dir=tb_running_log_dir),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                min_delta=0.001,
                patience=5 if is_head else self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_auc",
                mode="max",
                min_delta=0.001,
                factor=0.5,
                patience=3 if is_head else 4,
                min_lr=1e-6,
                verbose=1,
            ),
            self._create_ckpt_callbacks(phase),
        ]
        
   