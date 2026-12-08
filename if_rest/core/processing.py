import importlib
import io
import math
import os
import sys
import time
from typing import Dict, List, Optional, Union, Annotated

import aiohttp
import av
import cv2
import numpy as np
from fastapi import Depends

from if_rest.core.utils.image_provider import get_images
from if_rest.logger import logger
from if_rest.schemas import Images
from if_rest.settings import Settings

f_model = os.getenv("FACE_MODEL_CLASS", "face_model")
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
face_model = importlib.import_module(f_model, package=None)
FaceAnalysis = face_model.FaceAnalysis


def _display_matrix(frame) -> Optional[np.ndarray]:
    """Return the frame's 3x3 display matrix as 9 int32 values, or None."""
    side_data = frame.side_data.get('DISPLAYMATRIX')
    if side_data is None:
        return None
    return np.frombuffer(side_data, dtype=np.int32, count=9)


def _display_rotation(displaymatrix: Optional[np.ndarray]) -> float:
    """Port of ffmpeg's `get_rotation()` (fftools/cmdutils.c)."""
    theta = 0.0
    if displaymatrix is not None:
        # av_display_rotation_get(): matrix values are 16.16 fixed point
        a, b, d, e = (float(displaymatrix[i]) / (1 << 16) for i in (0, 1, 3, 4))
        scale0, scale1 = math.hypot(a, d), math.hypot(b, e)
        if scale0 != 0.0 and scale1 != 0.0:
            theta = float(round(math.degrees(math.atan2(b / scale1, a / scale0))))
    theta -= 360 * math.floor(theta / 360 + 0.9 / 360)
    if abs(theta - 90 * round(theta / 90)) > 2:
        logger.warning(f"Odd video rotation angle: {theta}")
    return theta


def _rotation_filters(displaymatrix: Optional[np.ndarray]) -> List[tuple]:
    """
    The filters ffmpeg/ffplay's autorotate inserts for a display matrix
    (fftools/ffmpeg_filter.c), including the flip variants.
    """
    theta = _display_rotation(displaymatrix)
    if abs(theta - 90) < 1:
        return [('transpose', 'cclock_flip' if displaymatrix[3] > 0 else 'clock')]
    if abs(theta - 180) < 1:
        filters = []
        if displaymatrix[0] < 0:
            filters.append(('hflip', None))
        if displaymatrix[4] < 0:
            filters.append(('vflip', None))
        return filters
    if abs(theta - 270) < 1:
        return [('transpose', 'clock_flip' if displaymatrix[3] < 0 else 'cclock')]
    if abs(theta) > 1:
        return [('rotate', f'{theta:f}*PI/180')]
    if displaymatrix is not None and displaymatrix[4] < 0:
        return [('vflip', None)]
    return []


def _build_video_filter_graph(stream, displaymatrix: Optional[np.ndarray]):
    """Build deinterlace (+ autorotate) filter graph. Returns (graph, buffer, sink)."""
    graph = av.filter.Graph()
    buffer = graph.add_buffer(template=stream)
    chain = [buffer, graph.add('bwdif', args='deint=interlaced:mode=send_field')]
    for name, args in _rotation_filters(displaymatrix):
        chain.append(graph.add(name, args) if args else graph.add(name))
    chain.append(graph.add('buffersink'))
    for src, dst in zip(chain, chain[1:]):
        src.link_to(dst)
    graph.configure()
    return graph, buffer, chain[-1]


class Processing:

    def __init__(self,
                 det_name: str = 'retinaface_r50_v1',
                 rec_name: str = 'arcface_r100_v1',
                 ga_name: str = 'genderage_v1',
                 mask_detector: str = 'mask_detector',
                 max_size: List[int] = None,
                 backend_name: str = 'trt',
                 max_rec_batch_size: int = 1,
                 max_det_batch_size: int = 1,
                 force_fp16: bool = False,
                 triton_uri=None,
                 root_dir: str = '/models',
                 **kwargs):
        """
        Processing class for detecting faces, extracting embeddings and drawing faces from images.

        Args:
            det_name (str): The name of the detection model to use. Defaults to 'retinaface_r50_v1'.
            rec_name (str): The name of the recognition model to use. Defaults to 'arcface_r100_v1'.
            ga_name (str): The name of the gender and age model to use. Defaults to 'genderage_v1'.
            mask_detector (str): The name of the mask detector model to use. Defaults to 'mask_detector'.
            max_size (List[int]): The maximum size for images. Defaults to [640, 480].
            backend_name (str): The backend name to use. Defaults to 'trt'.
            max_rec_batch_size (int): The maximum batch size for recognition. Defaults to 1.
            max_det_batch_size (int): The maximum batch size for detection. Defaults to 1.
            force_fp16 (bool): Whether to force FP16 mode. Defaults to False.
            triton_uri (str): The URI for Triton server. Defaults to None.
            root_dir (str): The root directory for models. Defaults to '/models'.
            dl_client (aiohttp.ClientSession): An asynchronous HTTP client session. Defaults to None.
        """

        if max_size is None:
            max_size = [640, 480]

        self.max_rec_batch_size = max_rec_batch_size
        self.max_det_batch_size = max_det_batch_size
        self.det_name = det_name
        self.rec_name = rec_name
        self.ga_name = ga_name
        self.max_size = max_size
        self.mask_detector = mask_detector
        self.force_fp16 = force_fp16
        self.backend_name = backend_name
        self.triton_uri = triton_uri
        self.root_dir = root_dir
        self.dl_client = None
        self.model: FaceAnalysis = None

    async def start(self, dl_client: aiohttp.ClientSession = None):
        self.dl_client = dl_client
        self.model = FaceAnalysis(det_name=self.det_name,
                                  rec_name=self.rec_name,
                                  ga_name=self.ga_name,
                                  mask_detector=self.mask_detector,
                                  max_size=self.max_size,
                                  max_rec_batch_size=self.max_rec_batch_size,
                                  max_det_batch_size=self.max_det_batch_size,
                                  backend_name=self.backend_name,
                                  force_fp16=self.force_fp16,
                                  triton_uri=self.triton_uri,
                                  root_dir=self.root_dir
                                  )

    async def extract(self,
                      images: Images,
                      max_size: List[int] = None,
                      threshold: float = 0.6,
                      limit_faces: int = 0,
                      min_face_size: int = 0,
                      embed_only: bool = False,
                      return_face_data: bool = False,
                      extract_embedding: bool = True,
                      extract_ga: bool = True,
                      return_landmarks: bool = False,
                      detect_masks: bool = False,
                      verbose_timings=True,
                      b64_decode=True,
                      img_req_headers=None,
                      **kwargs):
        """
        Extracts faces from images.

        Args:
            images (Dict[str, list]): A dictionary containing image data.
            max_size (List[int]): The maximum size for images. Defaults to None.
            threshold (float): The threshold for face detection. Defaults to 0.6.
            limit_faces (int): The maximum number of faces to detect. Defaults to 0.
            min_face_size (int): The minimum size of a face to detect. Defaults to 0.
            embed_only (bool): Whether to only extract embeddings. Defaults to False.
            return_face_data (bool): Whether to return face data. Defaults to False.
            extract_embedding (bool): Whether to extract embeddings. Defaults to True.
            extract_ga (bool): Whether to extract gender and age. Defaults to True.
            return_landmarks (bool): Whether to return landmarks. Defaults to False.
            detect_masks (bool): Whether to detect masks. Defaults to False.
            verbose_timings (bool): Whether to print verbose timings. Defaults to True.

        Returns:
            Dict[str, Union[List[Dict], bytes]]: A dictionary containing extracted faces and timing information.
        """

        if img_req_headers is None:
            img_req_headers = {}

        if not max_size:
            max_size = self.max_size

        t0 = time.time()

        tl0 = time.time()
        images = await get_images(images, decode=self.model.decode_required, session=self.dl_client,
                                  b64_decode=b64_decode, headers=img_req_headers)

        tl1 = time.time()
        took_loading = tl1 - tl0
        logger.debug(f'Reading images took: {took_loading * 1000:.3f} ms.')

        if embed_only:
            _faces_dict = await self.model.embed_crops(images,
                                                       extract_embedding=extract_embedding,
                                                       extract_ga=extract_ga,
                                                       detect_masks=detect_masks)
            return _faces_dict

        else:
            te0 = time.time()
            output = await self.model.embed(images,
                                            max_size=max_size,
                                            return_face_data=return_face_data,
                                            threshold=threshold,
                                            limit_faces=limit_faces,
                                            min_face_size=min_face_size,
                                            extract_embedding=extract_embedding,
                                            extract_ga=extract_ga,
                                            return_landmarks=return_landmarks,
                                            detect_masks=detect_masks
                                            )
            took_embed = time.time() - te0
            took = time.time() - t0
            output['took']['total_ms'] = took * 1000
            if verbose_timings:
                output['took']['read_imgs_ms'] = took_loading * 1000
                output['took']['embed_all_ms'] = took_embed * 1000

            return output

    async def extract_from_video(self,
                                video_url: str,
                                batch_size: int = 8,
                                max_size: List[int] = None,
                                threshold: float = 0.6,
                                limit_faces: int = 0,
                                min_face_size: int = 0,
                                embed_only: bool = False,
                                return_face_data: bool = False,
                                extract_embedding: bool = True,
                                extract_ga: bool = True,
                                return_landmarks: bool = False,
                                detect_masks: bool = False,
                                verbose_timings=True,
                                **kwargs):
        """
        Extracts faces from video frames in batches.

        Args:
            video_url (str): URL or path to the video file.
            batch_size (int): Number of frames to process in a batch.
            Other arguments are similar to extract().

        Returns:
            List[Dict]: List of results for each batch of frames.
        """

        if not max_size:
            max_size = self.max_size

        t0 = time.time()
        frames = []
        timestamps = []

        with av.open(video_url) as container:
            video_stream = container.streams.video[0]
            graph = None

            for frame in container.decode(video=0):
                if graph is None:
                    # Built lazily: the display matrix comes from the decoded frame's side data
                    graph, buffer, sink = _build_video_filter_graph(video_stream, _display_matrix(frame))
                buffer.push(frame)
                while True:
                    try:
                        filtered_frame = sink.pull()
                    except av.error.BlockingIOError:
                        break
                    except av.error.EOFError:
                        break

                    frames.append({'data': filtered_frame.to_ndarray(format='bgr24')})
                    timestamps.append(float(filtered_frame.time or 0.0))

                    if len(frames) == batch_size:
                        batch_result = await self._process_frame_batch(
                            frames, max_size, threshold, limit_faces, min_face_size,
                            embed_only, return_face_data, extract_embedding, extract_ga,
                            return_landmarks, detect_masks
                        )
                        for result in zip(batch_result['data'], timestamps):
                            yield { **result[0], 'time': result[1] }
                        frames.clear()
                        timestamps.clear()

            if graph is not None:
                graph.push(None)
            while graph is not None:
                try:
                    filtered_frame = sink.pull()
                except av.error.BlockingIOError:
                    break
                except av.error.EOFError:
                    break

                frames.append({'data': filtered_frame.to_ndarray(format='bgr24')})
                timestamps.append(float(filtered_frame.time or 0.0))

                if len(frames) == batch_size:
                    batch_result = await self._process_frame_batch(
                        frames, max_size, threshold, limit_faces, min_face_size,
                        embed_only, return_face_data, extract_embedding, extract_ga,
                        return_landmarks, detect_masks
                    )
                    for result in zip(batch_result['data'], timestamps):
                        yield { **result[0], 'time': result[1] }
                    frames.clear()
                    timestamps.clear()
        # Process any remaining frames
        if frames:
            batch_result = await self._process_frame_batch(
                frames, max_size, threshold, limit_faces, min_face_size,
                embed_only, return_face_data, extract_embedding, extract_ga,
                return_landmarks, detect_masks
            )
            for result in zip(batch_result['data'], timestamps):
                yield { **result[0], 'time': result[1] }

        took = time.time() - t0
        if verbose_timings:
            logger.debug(f"Processed video in {took * 1000:.3f} ms.")

    async def _process_frame_batch(self, frames, max_size, threshold, limit_faces, min_face_size,
                                  embed_only, return_face_data, extract_embedding, extract_ga,
                                  return_landmarks, detect_masks):
        if embed_only:
            return await self.model.embed_crops(
                frames,
                extract_embedding=extract_embedding,
                extract_ga=extract_ga,
                detect_masks=detect_masks
            )
        else:
            return await self.model.embed(
                frames,
                max_size=max_size,
                return_face_data=return_face_data,
                threshold=threshold,
                limit_faces=limit_faces,
                min_face_size=min_face_size,
                extract_embedding=extract_embedding,
                extract_ga=extract_ga,
                return_landmarks=return_landmarks,
                detect_masks=detect_masks
            )

    async def draw(self,
                   images: Images,
                   threshold: float = 0.6,
                   draw_landmarks: bool = True,
                   draw_scores: bool = True,
                   draw_sizes: bool = True,
                   limit_faces=0,
                   min_face_size: int = 0,
                   detect_masks: bool = False,
                   multipart=False,
                   dl_client: aiohttp.ClientSession = None,
                   **kwargs):

        """
        Draws faces on images.

        Args:
            images (Union[Dict[str, list], bytes]): The input image data.
            threshold (float): The threshold for face detection. Defaults to 0.6.
            draw_landmarks (bool): Whether to draw landmarks. Defaults to True.
            draw_scores (bool): Whether to draw scores. Defaults to True.
            draw_sizes (bool): Whether to draw sizes. Defaults to True.
            limit_faces (int): The maximum number of faces to detect. Defaults to 0.
            min_face_size (int): The minimum size of a face to detect. Defaults to 0.
            detect_masks (bool): Whether to detect masks. Defaults to False.
            multipart (bool): Whether the input is multipart data. Defaults to False.
            dl_client (aiohttp.ClientSession): An asynchronous HTTP client session. Defaults to None.

        Returns:
            bytes: The image with drawn faces.
        """

        if not multipart:
            images = await get_images(images, session=self.dl_client)
            image = images[0].get('data')
        else:
            __bin = np.fromstring(images, np.uint8)
            image = cv2.imdecode(__bin, cv2.IMREAD_COLOR)

        faces = await self.model.get([image],
                                     threshold=threshold,
                                     return_face_data=False,
                                     extract_embedding=False,
                                     extract_ga=False,
                                     limit_faces=limit_faces,
                                     min_face_size=min_face_size,
                                     detect_masks=detect_masks)

        image = np.ascontiguousarray(image)
        image = self.model.draw_faces(image, faces[0],
                                      draw_landmarks=draw_landmarks,
                                      draw_scores=draw_scores,
                                      draw_sizes=draw_sizes)

        is_success, buffer = cv2.imencode(".jpg", image)
        io_buf = io.BytesIO(buffer)
        return io_buf


processing: Processing | None = None


async def get_processing() -> Processing:
    global processing
    settings = Settings()
    if not processing:
        processing = Processing(det_name=settings.models.det_name, rec_name=settings.models.rec_name,
                                ga_name=settings.models.ga_name,
                                mask_detector=settings.models.mask_detector,
                                max_size=settings.models.max_size,
                                max_rec_batch_size=settings.models.rec_batch_size,
                                max_det_batch_size=settings.models.det_batch_size,
                                backend_name=settings.models.inference_backend,
                                force_fp16=settings.models.force_fp16,
                                triton_uri=settings.models.triton_uri,
                                root_dir='/models'
                                )
    return processing


ProcessingDep = Annotated[Processing, Depends(get_processing)]
