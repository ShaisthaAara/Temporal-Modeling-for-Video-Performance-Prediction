"""
Video Processing Pipeline using VideoMAE.

Extracts per-second embeddings from raw video files:
1. Load video and split into 1-second chunks
2. Each chunk: 16 frames at 224x224
3. VideoMAE extracts 768-d embedding per chunk
4. Concatenate 2 consecutive chunks -> 1536-d per second

Based on PDF Figure 2: Per-Second Video Representation
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Union
import warnings

try:
    from transformers import VideoMAEModel, VideoMAEImageProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    warnings.warn("transformers not installed. Install with: pip install transformers")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    warnings.warn("opencv-python not installed. Install with: pip install opencv-python")

try:
    from decord import VideoReader, cpu
    HAS_DECORD = True
except ImportError:
    HAS_DECORD = False
    warnings.warn("decord not installed. Install with: pip install decord")


class VideoFeatureExtractor:
    """
    Extract per-second embeddings from video using VideoMAE.

    Architecture (from PDF):
        Video -> Split into seconds -> Split into chunks
              -> VideoMAE (768-d per chunk)
              -> Concatenate chunks -> 1536-d per second
    """

    def __init__(
        self,
        model_name: str = "MCG-NJU/videomae-base",
        device: Optional[str] = None,
        frames_per_chunk: int = 16,
        chunks_per_second: int = 2,
        frame_size: Tuple[int, int] = (224, 224),
        use_fp16: bool = True,
    ):
        """
        Initialize the video feature extractor.

        Args:
            model_name: HuggingFace model name for VideoMAE
            device: Device to run on ('cuda', 'cpu', or None for auto)
            frames_per_chunk: Frames per VideoMAE input (default: 16)
            chunks_per_second: Number of chunks per second (default: 2)
            frame_size: Frame resolution (default: 224x224)
            use_fp16: Use half precision for faster inference
        """
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers required. Install with: pip install transformers")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.frames_per_chunk = frames_per_chunk
        self.chunks_per_second = chunks_per_second
        self.frame_size = frame_size
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

        # Load VideoMAE model and processor
        print(f"Loading VideoMAE model: {model_name}")
        self.processor = VideoMAEImageProcessor.from_pretrained(model_name)
        self.model = VideoMAEModel.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

        if self.use_fp16:
            self.model = self.model.half()

        # VideoMAE outputs 768-d embeddings
        # We concatenate 2 chunks -> 1536-d per second
        self.embedding_dim = 768
        self.output_dim = self.embedding_dim * chunks_per_second  # 1536

        print(f"VideoMAE loaded on {self.device}")
        print(f"Output dimension: {self.output_dim}-d per second")

    def load_video(
        self,
        video_path: Union[str, Path],
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Load video frames from file.

        Args:
            video_path: Path to video file
            start_time: Start time in seconds
            end_time: End time in seconds (None for full video)

        Returns:
            Tuple of (frames array [N, H, W, C], fps)
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        if HAS_DECORD:
            return self._load_with_decord(video_path, start_time, end_time)
        elif HAS_CV2:
            return self._load_with_cv2(video_path, start_time, end_time)
        else:
            raise ImportError("Need either decord or opencv-python for video loading")

    def _load_with_decord(
        self,
        video_path: Path,
        start_time: float,
        end_time: Optional[float],
    ) -> Tuple[np.ndarray, float]:
        """Load video using decord (faster)."""
        vr = VideoReader(str(video_path), ctx=cpu(0))
        fps = vr.get_avg_fps()
        total_frames = len(vr)

        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps) if end_time else total_frames

        # Clamp to valid range
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, total_frames))

        frame_indices = list(range(start_frame, end_frame))
        frames = vr.get_batch(frame_indices).asnumpy()

        return frames, fps

    def _load_with_cv2(
        self,
        video_path: Path,
        start_time: float,
        end_time: Optional[float],
    ) -> Tuple[np.ndarray, float]:
        """Load video using OpenCV."""
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps) if end_time else total_frames

        # Seek to start
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()
        return np.array(frames), fps

    def preprocess_frames(
        self,
        frames: np.ndarray,
        fps: float,
    ) -> List[np.ndarray]:
        """
        Split frames into per-second chunks for VideoMAE.

        Args:
            frames: Video frames [N, H, W, C]
            fps: Frames per second

        Returns:
            List of frame chunks, each [chunks_per_second, frames_per_chunk, H, W, C]
        """
        frames_per_second = int(fps)
        total_frames = len(frames)
        duration_seconds = total_frames / fps

        chunks_list = []

        for second in range(int(duration_seconds)):
            second_start = int(second * fps)
            second_end = int((second + 1) * fps)

            # Get frames for this second
            second_frames = frames[second_start:second_end]

            if len(second_frames) < self.frames_per_chunk:
                # Pad if not enough frames
                padding = np.repeat(
                    second_frames[-1:],
                    self.frames_per_chunk - len(second_frames),
                    axis=0
                )
                second_frames = np.concatenate([second_frames, padding], axis=0)

            # Split into chunks
            second_chunks = []
            frames_per_chunk_actual = len(second_frames) // self.chunks_per_second

            for chunk_idx in range(self.chunks_per_second):
                chunk_start = chunk_idx * frames_per_chunk_actual
                chunk_end = chunk_start + self.frames_per_chunk

                # Sample frames for this chunk
                if chunk_end <= len(second_frames):
                    chunk_frames = second_frames[chunk_start:chunk_end]
                else:
                    # Sample uniformly if not enough frames
                    indices = np.linspace(
                        chunk_start,
                        len(second_frames) - 1,
                        self.frames_per_chunk,
                        dtype=int
                    )
                    chunk_frames = second_frames[indices]

                # Resize frames
                resized_frames = []
                for frame in chunk_frames:
                    if HAS_CV2:
                        resized = cv2.resize(frame, self.frame_size)
                    else:
                        # Simple resize without cv2
                        from PIL import Image
                        img = Image.fromarray(frame)
                        img = img.resize(self.frame_size)
                        resized = np.array(img)
                    resized_frames.append(resized)

                second_chunks.append(np.array(resized_frames))

            chunks_list.append(second_chunks)

        return chunks_list

    @torch.no_grad()
    def extract_chunk_embedding(
        self,
        frames: np.ndarray,
    ) -> torch.Tensor:
        """
        Extract embedding for a single chunk using VideoMAE.

        Args:
            frames: Chunk frames [16, H, W, C]

        Returns:
            Embedding tensor [768]
        """
        # Prepare input for VideoMAE
        # Processor expects list of frames
        inputs = self.processor(
            list(frames),
            return_tensors="pt",
        )

        # Move to device
        pixel_values = inputs["pixel_values"].to(self.device)

        if self.use_fp16:
            pixel_values = pixel_values.half()

        # Forward pass
        outputs = self.model(pixel_values)

        # Get CLS token embedding (or mean pool)
        # VideoMAE outputs: last_hidden_state [batch, num_patches, 768]
        hidden_states = outputs.last_hidden_state

        # Use mean pooling over patches
        embedding = hidden_states.mean(dim=1).squeeze(0)  # [768]

        return embedding.float().cpu()

    def extract_features(
        self,
        video_path: Union[str, Path],
        start_time: float = 0.0,
        end_time: Optional[float] = None,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        Extract per-second embeddings from video.

        Args:
            video_path: Path to video file
            start_time: Start time in seconds
            end_time: End time in seconds
            show_progress: Show progress bar

        Returns:
            Per-second embeddings [duration, 1536]
        """
        # Load video
        frames, fps = self.load_video(video_path, start_time, end_time)
        print(f"Loaded {len(frames)} frames at {fps:.1f} FPS")

        # Preprocess into chunks
        chunks_list = self.preprocess_frames(frames, fps)
        print(f"Processing {len(chunks_list)} seconds of video")

        # Extract embeddings
        embeddings = []

        iterator = chunks_list
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(chunks_list, desc="Extracting features")
            except ImportError:
                pass

        for second_chunks in iterator:
            # Extract embedding for each chunk in this second
            chunk_embeddings = []
            for chunk_frames in second_chunks:
                emb = self.extract_chunk_embedding(chunk_frames)
                chunk_embeddings.append(emb)

            # Concatenate chunk embeddings -> 1536-d
            second_embedding = torch.cat(chunk_embeddings, dim=0)
            embeddings.append(second_embedding)

        # Stack all seconds
        features = torch.stack(embeddings, dim=0)  # [duration, 1536]

        return features

    def extract_features_batch(
        self,
        video_paths: List[Union[str, Path]],
        max_duration: int = 60,
    ) -> List[torch.Tensor]:
        """
        Extract features from multiple videos.

        Args:
            video_paths: List of video file paths
            max_duration: Maximum duration to process per video

        Returns:
            List of feature tensors
        """
        features_list = []

        for path in video_paths:
            try:
                features = self.extract_features(
                    path,
                    end_time=max_duration,
                    show_progress=False,
                )
                features_list.append(features)
            except Exception as e:
                print(f"Error processing {path}: {e}")
                features_list.append(None)

        return features_list


class SimpleVideoFeatureExtractor:
    """
    Simplified feature extractor that doesn't require VideoMAE.

    Uses basic visual features (histogram, motion) for testing.
    Not as powerful as VideoMAE but works without GPU.
    """

    def __init__(
        self,
        output_dim: int = 1536,
        frame_size: Tuple[int, int] = (224, 224),
    ):
        """
        Initialize simple extractor.

        Args:
            output_dim: Output embedding dimension
            frame_size: Frame resolution
        """
        if not HAS_CV2:
            raise ImportError("opencv-python required. Install with: pip install opencv-python")

        self.output_dim = output_dim
        self.frame_size = frame_size

    def load_video(
        self,
        video_path: Union[str, Path],
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Load video frames."""
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps) if end_time else total_frames

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, self.frame_size)
            frames.append(frame)

        cap.release()
        return np.array(frames), fps

    def extract_frame_features(self, frame: np.ndarray) -> np.ndarray:
        """Extract simple features from a single frame."""
        features = []

        # Color histograms (256 * 3 = 768)
        for channel in range(3):
            hist = cv2.calcHist([frame], [channel], None, [256], [0, 256])
            hist = hist.flatten() / hist.sum()
            features.append(hist)

        # Edge features using Sobel
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

        # Edge histogram (256 features)
        edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)
        edge_hist = cv2.calcHist([edge_mag.astype(np.float32)], [0], None, [256], [0, 256])
        edge_hist = edge_hist.flatten() / (edge_hist.sum() + 1e-8)
        features.append(edge_hist)

        return np.concatenate(features)

    def extract_features(
        self,
        video_path: Union[str, Path],
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Extract per-second features from video.

        Args:
            video_path: Path to video file
            start_time: Start time
            end_time: End time

        Returns:
            Features [duration, output_dim]
        """
        frames, fps = self.load_video(video_path, start_time, end_time)

        if len(frames) == 0:
            raise ValueError("No frames loaded from video")

        frames_per_second = max(1, int(fps))
        duration = len(frames) // frames_per_second

        embeddings = []

        for second in range(duration):
            start_idx = second * frames_per_second
            end_idx = start_idx + frames_per_second
            second_frames = frames[start_idx:end_idx]

            # Extract features from frames in this second
            frame_features = []
            for frame in second_frames:
                feat = self.extract_frame_features(frame)
                frame_features.append(feat)

            # Average features over the second
            second_feature = np.mean(frame_features, axis=0)

            # Pad or truncate to output_dim
            if len(second_feature) < self.output_dim:
                padding = np.zeros(self.output_dim - len(second_feature))
                second_feature = np.concatenate([second_feature, padding])
            else:
                second_feature = second_feature[:self.output_dim]

            embeddings.append(second_feature)

        features = torch.tensor(np.array(embeddings), dtype=torch.float32)
        return features


def create_feature_extractor(
    use_videomae: bool = True,
    device: Optional[str] = None,
) -> Union[VideoFeatureExtractor, SimpleVideoFeatureExtractor]:
    """
    Create appropriate feature extractor.

    Args:
        use_videomae: Whether to use VideoMAE (requires GPU)
        device: Device for VideoMAE

    Returns:
        Feature extractor instance
    """
    if use_videomae and HAS_TRANSFORMERS:
        try:
            return VideoFeatureExtractor(device=device)
        except Exception as e:
            print(f"Failed to load VideoMAE: {e}")
            print("Falling back to simple extractor")
            return SimpleVideoFeatureExtractor()
    else:
        return SimpleVideoFeatureExtractor()
