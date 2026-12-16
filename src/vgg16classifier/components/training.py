
# 1. Initialize environment FIRST
from vgg16classifier.utils.common import set_deterministic_environment
set_deterministic_environment(seed=42)
import tensorflow as tf
from pathlib import Path
import numpy as np
from typing import Callable
from vgg16classifier import logger
from vgg16classifier.components.run_metadata import (
    create_training_metadata,
    finish_training_metadata,
    run_metadata_path,
    write_run_metadata,
)
from vgg16classifier.config.configuration import ConfigurationManager
from vgg16classifier.entity.configaration_entities import TrainingConfig
from vgg16classifier.components.prepare_base_model import (
    VGG16Preprocessing,CircleMask,
)

import numpy as np
from pathlib import Path

# ==========================================
# 1. SET ENVIRONMENT BEFORE TENSORFLOW
# ==========================================


def get_balanced_class_weights(labels):
    """
    Calculates balanced class weights identical to sklearn's compute_class_weight.
    """
    labels = np.array(labels).astype(int)
    class_counts = np.bincount(labels)
    total_samples = len(labels)
    num_classes = len(np.unique(labels))
    
    class_weights = {}
    for class_id, count in enumerate(class_counts):
        if count > 0:
            class_weights[class_id] = total_samples / (num_classes * count)
    return class_weights


class ActivationMonitor(tf.keras.callbacks.Callback):
    def __init__(self, batch: tf.Tensor):
        super().__init__()
        self.batch = batch

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        probe = tf.keras.Model(
            self.model.input,
            [
                self.model.get_layer("head_global_average_pooling").output,
                self.model.get_layer("head_dense").output,
            ],
        )
        gap, dense = probe(self.batch, training=False)

        def max_abs(value: tf.Tensor) -> float:
            return float(
                tf.reduce_max(tf.abs(tf.cast(value, tf.float32))).numpy()
            )

        logger.info(
            "Activation monitor epoch %d: max|GAP|=%.1f, max|head_dense|=%.1f "
            "(float16 max 65504)",
            epoch + 1,
            max_abs(gap),
            max_abs(dense),
        )


class StabilityMonitor(tf.keras.callbacks.Callback):
    LAYERS = [
        "block1_conv2",
        "block3_conv3",
        "block5_conv3",
        "head_global_average_pooling",
        "head_dense",
    ]

    def __init__(self, val_batch: tf.Tensor, train_batch: tf.Tensor):
        super().__init__()
        self.val_batch = val_batch
        self.train_batch = train_batch

    def _peaks(
        self,
        probe: tf.keras.Model,
        batch: tf.Tensor,
        training: bool,
    ) -> dict[str, float | str]:
        peaks = []
        for output in probe(batch, training=training):
            output = tf.cast(output, tf.float32)
            if not bool(tf.reduce_all(tf.math.is_finite(output))):
                peaks.append("NaN/inf")
            else:
                peaks.append(round(float(tf.reduce_max(tf.abs(output))), 1))
        return dict(zip(self.LAYERS, peaks))

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        model = self.model
        probe = tf.keras.Model(
            model.input,
            [model.get_layer(name).output for name in self.LAYERS],
        )
        non_finite_weights = [
            weight.name
            for weight in model.weights
            if not np.isfinite(weight.numpy()).all()
        ]
        scale = getattr(model.optimizer, "dynamic_scale", None)
        scale_value = float(scale.numpy()) if scale is not None else "n/a"
        print(
            f"[ep {epoch + 1}] eval  max|act|: "
            f"{self._peaks(probe, self.val_batch, False)}"
        )
        print(
            f"[ep {epoch + 1}] train max|act|: "
            f"{self._peaks(probe, self.train_batch, True)} | "
            f"non-finite weights: {non_finite_weights[:3]} | "
            f"loss scale: {scale_value}"
        )


class Training:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.strategy = tf.distribute.MirroredStrategy()
        logger.info(f"Number of devices: {self.strategy.num_replicas_in_sync}")

    def _fine_tune_layer_names(self) -> set[str]:
        if self.config.params_model_architecture == "efficientnetv2s":
            return {
                layer.name
                for layer in self.model.layers
                if layer.name.startswith(("block6", "top_"))
                and layer.weights
                and not isinstance(layer, tf.keras.layers.BatchNormalization)
            }
        return set(self.config.params_fine_tune_layers)

    def get_base_model(self):
        custom_objects = {
            "preprocess_input": tf.keras.applications.vgg16.preprocess_input,
            "VGG16Preprocessing": VGG16Preprocessing,
            "CircleMask": CircleMask,
        }
        with self.strategy.scope():
            self.model = tf.keras.models.load_model(
                self.config.updated_base_model_path,
                custom_objects=custom_objects,
            )
            self._compile_model(self.config.params_learning_rate)

    def _compile_model(self, learning_rate: float) -> None:
        with self.strategy.scope():
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss=tf.keras.losses.BinaryCrossentropy(),
                metrics=[
                    tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                    tf.keras.metrics.Precision(name="precision"),
                    tf.keras.metrics.Recall(name="recall"),
                    tf.keras.metrics.AUC(name="auc"),
                    tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
                ],
            )
            
            
            
            
    def train_valid_generator(self):
        if getattr(self.config, "use_grouped_split", False):
            logger.info("Using StratifiedGroupKFold (lesion-aware) dataset pipeline from train_manifest.csv")
            self._grouped_csv_train_valid_generator()
        else:
            logger.info("Using legacy image_dataset_from_directory random split pipeline")
            self._directory_train_valid_generator()

        if not getattr(self, "train_filepaths", None):
            raise ValueError("No training samples were found")
        if not getattr(self, "valid_filepaths", None):
            raise ValueError("No validation samples were found")
        if len(self.train_filepaths) != len(self.train_labels):
            raise ValueError("Training filepaths and labels must have equal lengths")
        if len(self.valid_filepaths) != len(self.valid_labels):
            raise ValueError("Validation filepaths and labels must have equal lengths")
    def _grouped_csv_train_valid_generator(self):
        import pandas as pd
        from sklearn.model_selection import StratifiedGroupKFold

        manifest_path = Path(self.config.training_data_dir).parent / "train_manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"USE_GROUPED_SPLIT is enabled, but manifest was not found at: {manifest_path}"
            )

        manifest = pd.read_csv(manifest_path)

        n_splits = round(1.0 / self.config.validation_split)
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.config.SEED,
        )
        train_idx, val_idx = next(
            sgkf.split(X=manifest, y=manifest["target_class"], groups=manifest["lesion_id"])
        )

        tr_df = manifest.iloc[train_idx].reset_index(drop=True)
        val_df = manifest.iloc[val_idx].reset_index(drop=True)

        assert set(tr_df["lesion_id"]).isdisjoint(set(val_df["lesion_id"])), (
            "Train/Val lesion leakage detected!"
        )

        class_names = sorted(manifest["target_class"].unique())
        self.class_indices = {name: index for index, name in enumerate(class_names)}

        self.train_filepaths = tr_df["filepath"].tolist()
        self.valid_filepaths = val_df["filepath"].tolist()

        self.train_labels = [self.class_indices[c] for c in tr_df["target_class"]]
        self.valid_labels = [self.class_indices[c] for c in val_df["target_class"]]

        image_size = tuple(self.config.params_image_size[:-1])
        batch_size = self.config.params_batch_size

        def load_image(path, label):
            img = tf.io.read_file(path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, image_size)
            img = tf.cast(img, tf.float32)
            label = tf.expand_dims(tf.cast(label, tf.float32), axis=-1)
            return img, label

        def build_ds(paths, labels, is_training: bool):
            ds = tf.data.Dataset.from_tensor_slices((paths, labels))
            if is_training:
                ds = ds.shuffle(
                    buffer_size=len(paths),
                    seed=self.config.SEED,
                    reshuffle_each_iteration=True,
                )
            ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
            ds = ds.batch(batch_size)
            return ds.prefetch(buffer_size=tf.data.AUTOTUNE)

        self.train_dataset = build_ds(self.train_filepaths, self.train_labels, is_training=True)
        self.valid_dataset = build_ds(self.valid_filepaths, self.valid_labels, is_training=False)

    def _directory_train_valid_generator(self):
        # 1. Load Validation Dataset
        self.valid_dataset = tf.keras.utils.image_dataset_from_directory(
            directory=self.config.training_data_dir,
            validation_split=self.config.validation_split,
            subset="validation",
            seed=self.config.SEED,
            image_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            label_mode='binary'
        )

        # 2. Load Training Dataset
        self.train_dataset = tf.keras.utils.image_dataset_from_directory(
            directory=self.config.training_data_dir,
            validation_split=self.config.validation_split,
            subset="training",
            seed=self.config.SEED,
            image_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            label_mode='binary'
        )
        # BUG FIX: Safely extract perfect, unshuffled labels based on the static file paths
          # 3. Save class mapping
# --------------------------------------

        class_names = self.train_dataset.class_names

        self.class_indices = {
            name: index
            for index, name in enumerate(class_names)
        }      
         # Save file paths BEFORE map() / prefetch()
        logger.info("Saving file paths BEFORE map() / prefetch() as list, inside our object")
        self.train_filepaths = list(self.train_dataset.file_paths)
        self.valid_filepaths = list(self.valid_dataset.file_paths)


        # Extract exact labels from file paths
        logger.info("Extracting exact labels from file paths...")

        self.train_labels = [
            self.class_indices[Path(path).parent.name]
            for path in self.train_filepaths
        ]

        self.valid_labels = [
            self.class_indices[Path(path).parent.name]
            for path in self.valid_filepaths
        ]

        # Augmentation is part of the model and active only during training.
        self.train_dataset = self.train_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
        self.valid_dataset = self.valid_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save(path)

    def save_weights(self, path: Path, model: tf.keras.Model):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_weights(path)

    def train(
        self,
        callback_factory: Callable[
            [str], list[tf.keras.callbacks.Callback]
        ],
    ):
        best_checkpoints: list[tuple[str, float, Path]] = []
        best_validation_auc_by_phase: dict[str, float] = {}

        def record_best_checkpoint(
            phase: str,
            history: tf.keras.callbacks.History,
            callbacks: list[tf.keras.callbacks.Callback],
        ) -> None:
            validation_auc = history.history.get("val_auc", [])
            valid_auc = [
                float(score) for score in validation_auc if np.isfinite(score)
            ]
            if not valid_auc:
                raise RuntimeError(
                    f"Training phase {phase!r} produced no finite val_auc values"
                )
            best_validation_auc_by_phase[phase] = max(valid_auc)

            validation_loss = history.history.get("val_loss", [])
            valid_losses = [
                (index, float(loss))
                for index, loss in enumerate(validation_loss)
                if np.isfinite(loss)
            ]
            if not valid_losses:
                raise RuntimeError(
                    f"Training phase {phase!r} produced no finite val_loss values"
                )
            checkpoint_epoch, _ = min(valid_losses, key=lambda item: item[1])
            if (
                checkpoint_epoch >= len(validation_auc)
                or not np.isfinite(validation_auc[checkpoint_epoch])
            ):
                raise RuntimeError(
                    f"Best val_loss checkpoint for phase {phase!r} has no finite "
                    "val_auc value"
                )
            checkpoint_auc = float(validation_auc[checkpoint_epoch])

            checkpoint_callbacks = [
                callback
                for callback in callbacks
                if isinstance(callback, tf.keras.callbacks.ModelCheckpoint)
            ]
            if len(checkpoint_callbacks) != 1:
                raise RuntimeError(
                    f"Expected one ModelCheckpoint for phase {phase!r}, "
                    f"found {len(checkpoint_callbacks)}"
                )
            checkpoint_path = Path(checkpoint_callbacks[0].filepath)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Best checkpoint for phase {phase!r} was not saved: "
                    f"{checkpoint_path}"
                )
            best_checkpoints.append((phase, checkpoint_auc, checkpoint_path))

        repo_root = Path(__file__).resolve().parents[3]
        # Calculate balanced weights
        class_weight_dict = get_balanced_class_weights(self.train_labels)
        logger.info(f"Class weights: {class_weight_dict}")
        base_Model_config = ConfigurationManager().get_prepare_base_model_config()
        configured_fine_tune_layers = self._fine_tune_layer_names()
        metadata = create_training_metadata(
            repo_root=repo_root,
            dataset_root=Path(self.config.training_data_dir),
            train_filenames=self.train_filepaths,
            train_labels=self.train_labels,
            validation_filenames=self.valid_filepaths,
            validation_labels=self.valid_labels,
            class_indices=self.class_indices,
            parameters={
                "class_weight": class_weight_dict,
                "SEED": self.config.SEED,
                "epochs": self.config.params_epochs,
                "total_epochs": (
                    self.config.params_epochs
                    + self.config.params_fine_tune_epochs
                ),
                "batch_size": self.config.params_batch_size,
                "augmentation": self.config.params_is_augmentation,
                "augmentation_config": (
                    {
                        "random_flip": "horizontal_and_vertical",
                        "random_rotation_factor": base_Model_config.AUGMENTATION_ROTATION_FACTOR,
                        "random_zoom_factor": base_Model_config.RANDOM_ZOOM,
                        "random_contrast_factor": base_Model_config.AUGMENTATION_CONTRAST_FACTOR,
                        "random_brightness_factor": (
                            self.config.params_augmentation_brightness_factor
                        ),
                    }
                    if self.config.params_is_augmentation
                    else None
                ),
                "image_size": list(self.config.params_image_size),
                "validation_split": self.config.validation_split,
                "fine_tune_epochs": self.config.params_fine_tune_epochs,
                "fine_tune_layers": sorted(configured_fine_tune_layers),
                "model_architecture": self.config.params_model_architecture,
                "fine_tune_learning_rate": self.config.params_fine_tune_learning_rate,
                "head_dropout_rate": self.config.params_head_dropout_rate,
                "head_l2_strength": self.config.params_head_l2_strength,
                "early_stopping_patience": self.config.params_early_stopping_patience,
                "learning_rate": float(
                    tf.keras.backend.get_value(self.model.optimizer.learning_rate)
                ),
            },
            preprocessing={
                "target_size": list(self.config.params_image_size[:-1]),
                "color_mode": "rgb",
                "rescale": None,
                "model_architecture": self.config.params_model_architecture,
                "vgg16_preprocess_input": (
                    self.config.params_model_architecture == "vgg16"
                ),
                "efficientnetv2s_embedded_preprocessing": (
                    self.config.params_model_architecture == "efficientnetv2s"
                ),
                "circle_mask_background_fill": (
                    [123.68, 116.78, 103.94]
                    if self.config.params_model_architecture == "vgg16"
                    else 127.5
                ),
            },
            optimizer=(
                type(self.model.optimizer).__name__
                if self.model.optimizer is not None
                else None
            ),
            loss=str(self.model.loss),
            model_path=Path(self.config.trained_model_path),
        )
        # Keep every run in its own UTC-timestamped metadata file.
        metadata_path = run_metadata_path(self.config.metadata_dir, metadata)
        write_run_metadata(metadata_path, metadata)

        try:
            val_batch = next(iter(self.valid_dataset))[0]
            train_batch = next(iter(self.train_dataset))[0]
            head_callbacks = callback_factory("head")
            head_callbacks.append(ActivationMonitor(val_batch))
            if self.config.params_model_architecture == "vgg16":
                head_callbacks.append(StabilityMonitor(val_batch, train_batch))
            head_history = self.model.fit(
                self.train_dataset,
                epochs=self.config.params_epochs,
                validation_data=self.valid_dataset,
                callbacks=head_callbacks,
                class_weight=class_weight_dict,
            )
            record_best_checkpoint("head", head_history, head_callbacks)

            history = head_history.history
            if self.config.params_fine_tune_epochs > 0:
                completed_head_epochs = len(head_history.epoch)
                if not configured_fine_tune_layers:
                    raise ValueError(
                        "At least one fine-tune layer must be configured when "
                        "fine-tuning is enabled"
                    )
                head_layer_names = {
                    "head_dense",
                    "head_dropout",
                    "classifier",
                }
                available_layer_names = {
                    layer.name for layer in self.model.layers
                }
                missing_layers = configured_fine_tune_layers - available_layer_names
                if missing_layers:
                    raise ValueError(
                        "Configured fine-tune layers were not found in the model: "
                        f"{sorted(missing_layers)}"
                    )
                for layer in self.model.layers:
                    layer.trainable = (
                        layer.name in configured_fine_tune_layers
                        or layer.name in head_layer_names
                    )

                self._compile_model(self.config.params_fine_tune_learning_rate)
                fine_tune_callbacks = callback_factory("fine_tune")
                fine_tune_callbacks.append(ActivationMonitor(val_batch))
                if self.config.params_model_architecture == "vgg16":
                    fine_tune_callbacks.append(
                        StabilityMonitor(val_batch, train_batch)
                    )
                fine_tune_history = self.model.fit(
                    self.train_dataset,
                    initial_epoch=completed_head_epochs,
                    epochs=(
                        completed_head_epochs + self.config.params_fine_tune_epochs
                    ),
                    validation_data=self.valid_dataset,
                    callbacks=fine_tune_callbacks,
                    class_weight=class_weight_dict,
                )
                record_best_checkpoint(
                    "fine_tune",
                    fine_tune_history,
                    fine_tune_callbacks,
                )
                history = {
                    name: head_history.history[name]
                    + fine_tune_history.history[name]
                    for name in head_history.history
                }
                metadata["training"]["parameters"]["fine_tuned_layers"] = sorted(
                    configured_fine_tune_layers
                )

            selected_phase, selected_auc, selected_checkpoint = max(
                best_checkpoints,
                key=lambda candidate: candidate[1],
            )
            logger.info(
                "Selecting %s checkpoint with validation AUC %.6f from %s",
                selected_phase,
                selected_auc,
                selected_checkpoint,
            )
            self.model = tf.keras.models.load_model(
                selected_checkpoint,
                custom_objects={
                    "preprocess_input": (
                        tf.keras.applications.vgg16.preprocess_input
                    ),
                    "VGG16Preprocessing": VGG16Preprocessing,
                    "CircleMask": CircleMask,
                },
                compile=False,
            )
            metadata["training"]["parameters"]["best_validation_auc_by_phase"] = {
                phase: score
                for phase, score in best_validation_auc_by_phase.items()
            }
            metadata["training"]["parameters"][
                "checkpoint_validation_auc_by_phase"
            ] = {
                phase: score for phase, score, _ in best_checkpoints
            }
            metadata["training"]["parameters"]["selected_checkpoint_phase"] = (
                selected_phase
            )
            metadata["training"]["parameters"]["selected_checkpoint_val_auc"] = (
                selected_auc
            )
            self.save_model(
                path=self.config.trained_model_path,
                model=self.model,
            )
        except Exception as error:
            finish_training_metadata(
                metadata,
                status="failed",
                error=error,
            )
            try:
                write_run_metadata(metadata_path, metadata)
            except OSError:
                logger.exception("Could not persist failed training-run metadata")
            raise

        finish_training_metadata(
            metadata,
            status="completed",
            history=history,
            model_path=Path(self.config.trained_model_path),
        )
        write_run_metadata(metadata_path, metadata)

########New optimized code for speed on GPU using tf.data.Dataset and avoiding loops for class weight calculation.

class Training_Old:
    def __init__(self, config: TrainingConfig):
        self.config = config

    def get_base_model(self):
        self.model = tf.keras.models.load_model(
            self.config.updated_base_model_path,
            custom_objects={
                "VGG16Preprocessing": VGG16Preprocessing,
                "CircleMask": CircleMask,
            },
        )

    def train_valid_generator(self):

        datagenerator_kwargs = dict(
            validation_split=self.config.validation_split
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data_dir,
            subset="validation",
            shuffle=False,
            class_mode='binary',
            **dataflow_kwargs
        )

        if self.config.params_is_augmentation:
            train_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
                rotation_range=40,
                horizontal_flip=True,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                **datagenerator_kwargs
            )
        else:
            train_datagenerator = valid_datagenerator

        self.train_generator = train_datagenerator.flow_from_directory(
            directory=self.config.training_data_dir,
            subset="training",
            shuffle=True,
            class_mode='binary',
            **dataflow_kwargs
        )

    @staticmethod
    def save_model(path: Path, model: tf.keras.Model):
        model.save(path)
    import numpy as np

    def get_balanced_class_weights(labels):
        """
        Calculates balanced class weights identical to sklearn's compute_class_weight.
        """
        # Count how many times each class appears
        class_counts = np.bincount(labels)
        total_samples = len(labels)
        num_classes = len(np.unique(labels))
        
        # Calculate the weight for each class
        class_weights = {}
        for class_id, count in enumerate(class_counts):
            if count > 0: # Avoid division by zero
                class_weights[class_id] = total_samples / (num_classes * count)
                
        return class_weights

    def train(self, callback_list: list):
        if self.train_generator.class_indices != self.valid_generator.class_indices:
            raise ValueError("Training and validation class mappings do not match")

        repo_root = Path(__file__).resolve().parents[3]
        class_indices = dict(self.train_generator.class_indices)
        metadata = create_training_metadata(
            repo_root=repo_root,
            dataset_root=Path(self.config.training_data_dir),
            train_filenames=self.train_generator.filenames,
            train_labels=self.train_generator.classes,
            validation_filenames=self.valid_generator.filenames,
            validation_labels=self.valid_generator.classes,
            class_indices=class_indices,
            parameters={
                "class_weight": "class_weight_dict",
                "SEED": self.config.params_seed,
                "epochs": self.config.params_epochs,    
                "batch_size": self.config.params_batch_size,
                "augmentation": self.config.params_is_augmentation,
                "image_size": list(self.config.params_image_size),
                "validation_split": self.config.validation_split,
                "use_grouped_split": getattr(self.config, "use_grouped_split", False),
                "learning_rate": float(
                    tf.keras.backend.get_value(self.model.optimizer.learning_rate)
                ),
            },
            preprocessing={
                "target_size": list(self.config.params_image_size[:-1]),
                "color_mode": "rgb",
                "rescale": None,
                "vgg16_preprocess_input": False,
            },
            optimizer=(
                type(self.model.optimizer).__name__
                if self.model.optimizer is not None
                else None
            ),
            loss=str(self.model.loss),
            model_path=Path(self.config.trained_model_path),
        )
        metadata_path = run_metadata_path(self.config.metadata_dir, metadata)
        write_run_metadata(metadata_path, metadata)
        # 1. Extract labels from the tf.data.Dataset
        # (Assuming your dataset is named 'train_dataset')
        train_labels = np.concatenate([y.numpy() for x, y in self.train_generator], axis=0)

        # If your labels are one-hot encoded (e.g., shape is (batch_size, 2)), convert to 1D:
        if len(train_labels.shape) > 1 and train_labels.shape[1] > 1:
            train_labels = np.argmax(train_labels, axis=1)
        # 2. Compute the balanced class weights
        # 3. Convert to dictionary
        # INSTANT: No looping required
        labels = self.train_generator.classes
        try:
            self.model.compile(
            optimizer=tf.keras.optimizers.SGD(learning_rate=self.config.params_learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                "accuracy",
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall(),
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.BinaryAccuracy()
                 ]
             )

            history = self.model.fit(
                self.train_generator,
                epochs=self.config.params_epochs,
                validation_data=self.valid_generator,
                callbacks=callback_list,
                class_weight=get_balanced_class_weights(labels),
            )
            self.save_model(
                path=self.config.trained_model_path,
                model=self.model,
            )
        except Exception as error:
            finish_training_metadata(
                metadata,
                status="failed",
                error=error,
            )
            try:
                write_run_metadata(metadata_path, metadata)
            except OSError:
                logger.exception("Could not persist failed training-run metadata")
            raise

        finish_training_metadata(
            metadata,
            status="completed",
            history=history.history,
            model_path=Path(self.config.trained_model_path),
        )
        write_run_metadata(metadata_path, metadata)