"""Tests for the newly ported rsgispy.tools modules."""

import io
import os
import stat
import sys
import types
from unittest.mock import patch

import numpy as np
import pyproj
import pytest
import rasterio
from PIL import Image

import rsgispy
import rsgispy.tools.ftp as ftp
import rsgispy.tools.http as http
import rsgispy.tools.imaging as imaging
import rsgispy.tools.maths as maths
import rsgispy.tools.projection as projection
import rsgispy.tools.tilecache as tilecache
import rsgispy.tools.utm as utm
import rsgispy.tools.web as web
import rsgispy.tools.wmts as wmts


def test_maths_round_to_nearest_val():
    assert maths.round_to_nearest_val(12.3, 5, rsgispy.ROUND_NEAREST) == 10.0
    assert maths.round_to_nearest_val(12.6, 5, rsgispy.ROUND_NEAREST) == 15.0
    assert maths.round_to_nearest_val(10.1, 5, rsgispy.ROUND_UP) == 15.0
    assert maths.round_to_nearest_val(14.9, 5, rsgispy.ROUND_DOWN) == 10.0

    arr = np.array([1.2, 4.8, 7.5])
    out = maths.round_to_nearest_val(arr, 2.0, rsgispy.ROUND_UP)
    assert np.allclose(out, [2.0, 6.0, 8.0])

    with pytest.raises(rsgispy.RSGISPyException):
        maths.round_to_nearest_val(1.0, 1.0, 999)


def test_projection_utilities():
    crs = projection.get_crs_obj(4326)
    assert isinstance(crs, pyproj.CRS)
    wkt = projection.get_wkt_from_epsg_code(4326)
    assert isinstance(wkt, str) and len(wkt) > 0
    epsg = projection.get_epsg_code_from_wkt(wkt)
    assert epsg == 4326

    dx_m, dy_m = projection.degrees_to_metres(52.4, 0.001, 0.001)
    dlon, dlat = projection.metres_to_degrees(52.4, dx_m, dy_m)
    assert np.isclose(dlon, 0.001, rtol=1e-4)
    assert np.isclose(dlat, 0.001, rtol=1e-4)

    coord_str = projection.get_deg_coord_as_str(52.415, -4.082, n_chars=4)
    assert isinstance(coord_str, str)
    assert "n" in coord_str and "w" in coord_str

    dist = projection.great_circle_distance((-4.08, 52.41), (-4.08, 53.41))
    assert 110000 < dist < 112500


def test_utm_conversions_and_zones():
    assert utm.epsg_for_utm(30, "N") == 32630
    assert utm.epsg_for_utm(30, "S") == 32730
    assert utm.utm_from_epsg(32630) == (30, "N")
    assert utm.utm_from_epsg(32730) == (30, "S")

    easting, northing, zone, letter = utm.from_latlon(52.415, -4.082)
    assert zone == 30
    assert letter == "U"
    lat, lon = utm.to_latlon(easting, northing, zone, letter)
    assert np.isclose(lat, 52.415, atol=1e-5)
    assert np.isclose(lon, -4.082, atol=1e-5)

    assert utm.latlon_to_zone_number(52.415, -4.082) == 30
    assert utm.latitude_to_zone_letter(52.415) == "U"
    assert utm.zone_number_to_central_longitude(30) == -3.0
    assert utm.check_valid_zone(30, "U")

    min_e, max_e = utm.min_max_eastings_for_lat(52.415, zone=30)
    assert min_e < max_e

    lats = np.array([52.4, 52.5, 52.45])
    lons = np.array([-4.0, -4.1, -3.9])
    zones = utm.latlon_arr_to_utm_zone_number(lats, lons)
    assert np.all(zones == 30)
    assert utm.latlon_to_mode_utm_zone_number(lats, lons) == 30

    splits = utm.split_wgs84_bbox_utm_zones([-7.0, 1.0, 51.0, 53.0])
    assert len(splits) >= 2
    assert splits[0][0] == 29

    with pytest.raises(rsgispy.RSGISPyException):
        utm.to_latlon(easting, northing, zone)
    with pytest.raises(rsgispy.RSGISPyException):
        utm.to_latlon(easting, northing, zone, zone_letter="U", northern=True)
    with pytest.raises(rsgispy.RSGISPyException):
        utm.from_latlon(np.array([-10.0, 10.0]), np.array([-4.0, -4.0]))


def test_tilecache_roundtrips(tmp_path):
    res0 = tilecache.resolution(0)
    res1 = tilecache.resolution(1)
    assert np.isclose(res0 / 2.0, res1)

    assert tilecache.truncate_lng_lat(190.0, 95.0) == (180.0, 90.0)

    tx, ty, tz = tilecache.get_tile_for_point(-4.08, 52.41, 10, tms=False)
    assert tz == 10
    bbox = tilecache.get_tile_bbox(tx, ty, tz, tms=False)
    assert bbox[0] <= -4.08 <= bbox[1]
    assert bbox[2] <= 52.41 <= bbox[3]

    tl_lon, tl_lat = tilecache.get_tile_tl_lonlat(tx, ty, tz, tms=False)
    assert np.isclose(tl_lon, bbox[0])
    assert np.isclose(tl_lat, bbox[3])

    fx, fy, fz = tilecache.flip_xyz_tms_tiles(tx, ty, tz)
    bx, by, bz = tilecache.flip_xyz_tms_tiles(fx, fy, fz)
    assert (bx, by, bz) == (tx, ty, tz)

    mx, my = tilecache.get_web_mercator_xy(-4.08, 52.41)
    rlon, rlat = tilecache.get_xy_mercator_lonlat(mx, my)
    assert np.isclose(rlon, -4.08, atol=1e-5)
    assert np.isclose(rlat, 52.41, atol=1e-5)

    bounds = tilecache.xy_mercator_bounds(tx, ty, tz, tms=False)
    assert bounds[0] < bounds[1] and bounds[2] < bounds[3]

    qk = tilecache.get_quadkey_for_tile_path(tx, ty, tz, tms=False)
    assert tilecache.get_tile_path_from_quadkey(qk, tms=False) == (tx, ty, tz)

    tiles = tilecache.get_tiles([-4.1, -4.05, 52.4, 52.43], [10], tms=False)
    assert 10 in tiles and len(tiles[10]) >= 1

    # Test convert_between_tms_xyz renaming
    z_dir = tmp_path / "2" / "1"
    z_dir.mkdir(parents=True)
    tile_file = z_dir / "0.png"
    tile_file.write_bytes(b"png")
    tilecache.convert_between_tms_xyz(str(tmp_path))
    assert (z_dir / "3.png").exists()


def test_imaging_gif_qr_exif_and_pdf(tmp_path, monkeypatch):
    # GIF animation
    im1_path = tmp_path / "im1.png"
    im2_path = tmp_path / "im2.png"
    im1 = Image.new("RGB", (32, 32), color=(255, 0, 0))
    im2 = Image.new("RGB", (32, 32), color=(0, 255, 0))
    exif = im1.getexif()
    exif[0x010F] = "TestCam"
    im1.save(im1_path, exif=exif.tobytes())
    im2.save(im2_path)

    if imaging.HAVE_IMAGEIO:
        gif_path = tmp_path / "anim.gif"
        imaging.animate_img_set(
            [str(im1_path), str(im2_path)],
            str(gif_path),
            fps=2,
            resize=True,
            out_x_size=16,
            tmp_dir=str(tmp_path / "gif_tmp"),
        )
        assert gif_path.exists()

    # PIL EXIF listing
    imaging.list_exif_info_pil(str(im1_path))

    # QR code
    if imaging.HAVE_QRCODE:
        qr_path = tmp_path / "qr.png"
        imaging.create_qr_code(str(qr_path), "https://example.com")
        assert qr_path.exists()

    # PDF blank page + image extraction via PyMuPDF
    if imaging.HAVE_PYMUPDF:
        fitz_mod = imaging.fitz_mod
        pdf_path = tmp_path / "sample.pdf"
        doc = fitz_mod.open()
        page = doc.new_page(width=200, height=200)
        page.insert_image(fitz_mod.Rect(10, 10, 100, 100), filename=str(im1_path))
        doc.save(str(pdf_path))
        doc.close()

        blank_pdf = tmp_path / "with_blanks.pdf"
        imaging.add_pdf_blank_pages(str(pdf_path), str(blank_pdf))
        assert blank_pdf.exists()
        with fitz_mod.open(str(blank_pdf)) as out_doc:
            assert len(out_doc) == 2

        extract_dir = tmp_path / "extracted"
        extract_dir.mkdir()
        imaging.extract_images_from_pdf(str(pdf_path), str(extract_dir))
        assert len(list(extract_dir.iterdir())) >= 1

    # ExifTool wrapper test (mocked)

    class _FakeExifToolHelper:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def get_metadata(self, path):
            return [{"EXIF:Make": "TestCam", "File:FileName": os.path.basename(path)}]

    fake_mod = types.ModuleType("exiftool")
    fake_mod.ExifToolHelper = _FakeExifToolHelper
    monkeypatch.setattr(imaging, "exiftool", fake_mod)
    exif_dict = imaging.get_exif_info(str(im1_path))
    assert exif_dict["EXIF:Make"] == "TestCam"
    imaging.list_exif_info(str(im1_path))


def test_web_http_and_ftp(tmp_path, monkeypatch):
    html = (
        '<html><body>'
        '<img src="a.jpg"><img src="/sub/b.png">'
        '<a href="doc1.pdf">doc1</a><a href="http://other.org/doc2.pdf">doc2</a>'
        '</body></html>'
    )

    import json as _json

    class _SimpleResp:
        def __init__(self, text="", status_code=200, json_data=None, content=b""):
            self.text = _json.dumps(json_data) if (json_data is not None and not text) else text
            self.status_code = status_code
            self.reason = "OK"
            self.headers = {}
            self._json = json_data
            self._content = content

        def raise_for_status(self):
            if self.status_code >= 400:
                raise web.requests.HTTPError("err")

        def json(self):
            return self._json

        def iter_content(self, chunk_size=8192):
            yield self._content

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    if web.HAVE_BS4 and web.HAVE_REQUESTS:
        monkeypatch.setattr(
            web.requests, "get", lambda url, timeout=30.0: _SimpleResp(text=html)
        )
        imgs = web.find_web_imgs("https://example.com/dir/page.html", file_ext="jpg")
        assert imgs == ["https://example.com/dir/a.jpg"]
        pdfs = web.find_web_files("https://example.com/dir/page.html", file_ext="pdf")
        assert "https://example.com/dir/doc1.pdf" in pdfs
        assert "http://other.org/doc2.pdf" in pdfs

    # http
    http_db = str(tmp_path / "http_db.db")
    http.create_file_listings_db(
        db_file=http_db, file_urls={"f1.txt": "https://example.com/f1.txt"}
    )

    if http.HAVE_REQUESTS:
        monkeypatch.setattr(
            http.requests,
            "head",
            lambda url, timeout=30.0: _SimpleResp(status_code=200),
        )
        assert http.check_url_exists("https://example.com")

        monkeypatch.setattr(
            http.requests,
            "post",
            lambda url, data=None, headers=None, timeout=60.0: _SimpleResp(
                json_data={"ok": True}
            ),
        )
        assert http.send_http_json_request("https://example.com/api") == {"ok": True}

        class _FakeHTTPSession:
            def __init__(self):
                self.headers = {}
                self.auth = None

            def get(self, url, **kwargs):
                return _SimpleResp(content=b"abc123")

        monkeypatch.setattr(http.requests, "Session", _FakeHTTPSession)
        out_http_dir = tmp_path / "http_dl"
        out_http_dir.mkdir()
        http.download_http_files_use_lst_db(
            db_file=http_db, out_dir_path=str(out_http_dir)
        )
        assert (out_http_dir / "f1.txt").read_bytes() == b"abc123"

    # ftp
    class _FakeFTP:
        def __init__(self, url, timeout=300):
            self.cwd_path = "/"

        def login(self, user="", passwd=""):
            return None

        def mlsd(self, path, facts=None):
            if path == "/root":
                return [
                    ("sub", {"type": "dir"}),
                    ("file1.txt", {"type": "file"}),
                ]
            return [("file2.tif", {"type": "file"})]

        def cwd(self, path):
            self.cwd_path = path

        def retrlines(self, cmd, callback):
            callback("drwxr-xr-x 1 user group 0 Jan 1 00:00 dest")

        def mkd(self, dirname):
            return dirname

        def retrbinary(self, cmd, callback):
            callback(b"ftp-data")

        def storbinary(self, cmd, fp):
            fp.read()

        def quit(self):
            return None

    monkeypatch.setattr(ftp.ftplib, "FTP", _FakeFTP)
    listings, file_paths = ftp.get_ftp_file_listings("ftp.example.com", "/root")
    assert listings["/root"] == ["/root/file1.txt"]
    assert "/root/sub/file2.tif" in file_paths

    ftp_db = str(tmp_path / "ftp_db.db")
    ftp.create_file_listings_db(
        db_file=ftp_db, ftp_url="ftp.example.com", ftp_path="/root"
    )
    filtered_db = str(tmp_path / "ftp_filtered.db")
    ftp.filter_file_listings_db(
        db_file=ftp_db, filter_vals=[".tif"], out_db_file=filtered_db
    )

    ftp_out = tmp_path / "ftp_dl"
    ftp_out.mkdir()
    ftp.download_files_use_lst_db(db_file=filtered_db, out_dir_path=str(ftp_out))
    assert (ftp_out / "file2.tif").read_bytes() == b"ftp-data"

    up_file = tmp_path / "upload.txt"
    up_file.write_bytes(b"up")
    assert ftp.upload_ftp_file(str(up_file), "ftp.example.com", "/dest")


def test_wmts_layer_list_and_render(tmp_path, monkeypatch):
    # Create a fake 256x256 RGB PNG tile in memory
    tile_buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(12, 34, 56)).save(tile_buf, format="PNG")
    tile_png = tile_buf.getvalue()

    class _FakeTileMatrix:
        def __init__(self, ident, scale_denom, top_left, tw=256, th=256, nw=4, nh=4):
            self.identifier = ident
            self.scaledenominator = scale_denom
            self.topleftcorner = top_left
            self.tilewidth = tw
            self.tileheight = th
            self.matrixwidth = nw
            self.matrixheight = nh

    class _FakeTMS:
        def __init__(self):
            self.crs = "EPSG:3857"
            self.tilematrix = {
                "0": _FakeTileMatrix("0", 559082264.0287178, (-20037508.34, 20037508.34))
            }

    class _FakeLayer:
        def __init__(self):
            self.tilematrixsets = ["GoogleMapsCompatible"]
            self.styles = {"default": {}}

    class _FakeWMTS:
        def __init__(self, url):
            self.contents = {"layer_a": _FakeLayer(), "layer_b": _FakeLayer()}
            self.tilematrixsets = {"GoogleMapsCompatible": _FakeTMS()}

        def gettile(self, **kwargs):
            return io.BytesIO(tile_png)

    fake_owslib = types.ModuleType("owslib")
    fake_owslib_wmts = types.ModuleType("owslib.wmts")
    fake_owslib_wmts.WebMapTileService = _FakeWMTS
    fake_owslib.wmts = fake_owslib_wmts
    monkeypatch.setitem(sys.modules, "owslib", fake_owslib)
    monkeypatch.setitem(sys.modules, "owslib.wmts", fake_owslib_wmts)

    lyrs = wmts.get_wmts_layer_list("https://example.com/wmts", name_filter="_a")
    assert lyrs == ["layer_a"]

    out_tif = tmp_path / "wmts_out.tif"
    wmts.get_wmts_as_img(
        wmts_url="https://example.com/wmts",
        wmts_lyr="layer_a",
        bbox=(-500000.0, 500000.0, 5000000.0, 6000000.0),
        bbox_epsg=3857,
        output_img=str(out_tif),
        gdalformat="GTIFF",
        zoom_level="0",
        tmp_dir=str(tmp_path / "wmts_tmp"),
    )
    assert out_tif.exists()
    with rasterio.open(out_tif) as src:
        assert src.count == 3
        data = src.read()
        assert data.shape[1] > 0 and data.shape[2] > 0


def test_optional_requests_missing_tools(tmp_path):
    """Verify web and http prevent executing optional-dep functions when missing."""
    import importlib
    from unittest.mock import patch

    import rsgispy.tools as rtools

    orig_web = web
    orig_http = http
    blocked_req = {"requests": None, "requests.exceptions": None}
    blocked_bs4 = {"bs4": None}
    try:
        with patch.dict(sys.modules, blocked_bs4):
            sys.modules.pop("rsgispy.tools.web", None)
            web_mod_no_bs4 = importlib.import_module("rsgispy.tools.web")

        assert not web_mod_no_bs4.HAVE_BS4
        for fn_name in ("find_web_imgs", "find_web_files"):
            assert hasattr(web_mod_no_bs4, fn_name)
            assert fn_name in web_mod_no_bs4.__all__
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            web_mod_no_bs4.find_web_imgs("https://example.com")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            web_mod_no_bs4.find_web_files("https://example.com")

        with patch.dict(sys.modules, blocked_req):
            sys.modules.pop("rsgispy.tools.web", None)
            sys.modules.pop("rsgispy.tools.http", None)
            web_mod = importlib.import_module("rsgispy.tools.web")
            http_mod = importlib.import_module("rsgispy.tools.http")

        assert not web_mod.HAVE_REQUESTS
        for fn_name in ("find_web_imgs", "find_web_files"):
            assert hasattr(web_mod, fn_name)
            assert fn_name in web_mod.__all__
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            web_mod.find_web_imgs("https://example.com")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            web_mod.find_web_files("https://example.com")

        assert not http_mod.HAVE_REQUESTS
        for fn_name in (
            "check_url_exists",
            "check_http_response",
            "send_http_json_request",
            "download_file_http",
        ):
            assert hasattr(http_mod, fn_name)
            assert fn_name in http_mod.__all__
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            http_mod.check_url_exists("https://example.com")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            http_mod.check_http_response(None, "https://example.com")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            http_mod.send_http_json_request("https://example.com", {})
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            http_mod.download_file_http("https://example.com", str(tmp_path / "a.txt"))

        for sym_name in (
            "RSGISPyResponseException",
            "wget_download_file",
        ):
            assert hasattr(http_mod, sym_name)
            assert sym_name in http_mod.__all__

        for sym_name in (
            "create_file_listings_db",
            "download_http_files_use_lst_db",
        ):
            assert hasattr(http_mod, sym_name)
            assert sym_name in http_mod.__all__

        db_path = str(tmp_path / "http_db.db")
        http_mod.create_file_listings_db(
            db_path, {"a.txt": "https://example.com/a.txt"}
        )
        with pytest.raises(rsgispy.RSGISPyException):
            http_mod.download_http_files_use_lst_db(
                db_path, str(tmp_path), use_wget=False
            )
    finally:
        sys.modules["rsgispy.tools.web"] = orig_web
        sys.modules["rsgispy.tools.http"] = orig_http
        rtools.web = orig_web
        rtools.http = orig_http


def test_optional_imaging_missing():
    """Verify imaging exposes functions and raises RSGISPyException when deps missing."""
    import importlib
    from unittest.mock import patch

    import rsgispy.tools as rtools

    orig_imaging = imaging
    try:
        with patch.dict(
            sys.modules,
            {
                "imageio": None,
                "imageio.v2": None,
                "qrcode": None,
                "pymupdf": None,
                "fitz": None,
            },
        ):
            sys.modules.pop("rsgispy.tools.imaging", None)
            img_mod = importlib.import_module("rsgispy.tools.imaging")

        assert not img_mod.HAVE_IMAGEIO
        assert not img_mod.HAVE_PYMUPDF
        assert not img_mod.HAVE_QRCODE
        for fn_name in (
            "animate_img_set",
            "list_exif_info",
            "get_exif_info",
            "extract_images_from_pdf",
            "add_pdf_blank_pages",
            "create_qr_code",
        ):
            assert hasattr(img_mod, fn_name)
            assert fn_name in img_mod.__all__

        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            img_mod.animate_img_set([], "out.gif")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            img_mod.extract_images_from_pdf("a.pdf", ".")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            img_mod.add_pdf_blank_pages("a.pdf", "b.pdf")
        with pytest.raises(rsgispy.RSGISPyException, match="pip install"):
            img_mod.create_qr_code("qr.png", "hello")

        assert hasattr(img_mod, "list_exif_info_pil")
        assert "list_exif_info_pil" in img_mod.__all__

        # Also verify fallback from pymupdf -> fitz when only pymupdf is missing
        fake_fitz = types.ModuleType("fitz")
        with patch.dict(sys.modules, {"pymupdf": None, "fitz": fake_fitz}):
            sys.modules.pop("rsgispy.tools.imaging", None)
            img_mod_fitz = importlib.import_module("rsgispy.tools.imaging")
        assert img_mod_fitz.HAVE_PYMUPDF
        assert img_mod_fitz.fitz_mod is fake_fitz
        for fn_name in ("extract_images_from_pdf", "add_pdf_blank_pages"):
            assert hasattr(img_mod_fitz, fn_name)
            assert fn_name in img_mod_fitz.__all__
    finally:
        sys.modules["rsgispy.tools.imaging"] = orig_imaging
        rtools.imaging = orig_imaging


def test_utm_zone_number_at_180_is_1():
    """Longitude 180 is the same meridian as -180: zone 1, not 61."""
    import rsgispy.tools.utm as utm_mod  # pylint: disable=import-outside-toplevel

    assert utm_mod.latlon_to_zone_number(10.0, 180.0) == 1
    assert utm_mod.latlon_to_zone_number(10.0, -180.0) == 1
    assert utm_mod.latlon_to_zone_number(10.0, 179.9) == 60
    zones = utm_mod.latlon_arr_to_utm_zone_number(
        np.array([10.0, 10.0, 10.0]), np.array([180.0, -180.0, 179.9])
    )
    assert zones.tolist() == [1, 1, 60]


def test_utm_from_epsg_validates_code():
    """utm_from_epsg rejects codes that are not WGS84 UTM zones."""
    import rsgispy.tools.utm as utm_mod  # pylint: disable=import-outside-toplevel

    assert utm_mod.utm_from_epsg(32601) == (1, "N")
    assert utm_mod.utm_from_epsg(32760) == (60, "S")
    for bad in (4326, 32600, 32661, 32700, 32761, 27700):
        with pytest.raises(rsgispy.RSGISPyException):
            utm_mod.utm_from_epsg(bad)


def test_split_wgs84_bbox_utm_zones_exceptions_and_antimeridian():
    """The Norway and Svalbard exceptions and antimeridian bboxes are split right."""
    import rsgispy.tools.utm as utm_mod  # pylint: disable=import-outside-toplevel

    # Norway: zone 32 is widened to 3-12 E between 56 and 64 N.
    assert utm_mod.split_wgs84_bbox_utm_zones((4.0, 5.5, 58.0, 60.0)) == [
        [32, [4.0, 5.5, 58.0, 60.0]]
    ]
    # Svalbard: zone 33 covers 9-21 E between 72 and 84 N.
    assert utm_mod.split_wgs84_bbox_utm_zones((10.0, 20.0, 75.0, 78.0)) == [
        [33, [10.0, 20.0, 75.0, 78.0]]
    ]
    # Across the Norway band edge: zone 31 below 56 N, zone 32 above.
    assert utm_mod.split_wgs84_bbox_utm_zones((4.0, 5.0, 54.0, 58.0)) == [
        [31, [4.0, 5.0, 54.0, 56.0]],
        [32, [4.0, 5.0, 56.0, 58.0]],
    ]
    # Standard zones are unchanged.
    assert utm_mod.split_wgs84_bbox_utm_zones((-7.0, 1.0, 51.0, 53.0)) == [
        [29, [-7.0, -6.0, 51.0, 53.0]],
        [30, [-6.0, 0.0, 51.0, 53.0]],
        [31, [0.0, 1.0, 51.0, 53.0]],
    ]
    # MinX > MaxX crosses the antimeridian: zones 60 and 1.
    assert utm_mod.split_wgs84_bbox_utm_zones((178.0, -178.0, 10.0, 12.0)) == [
        [60, [178.0, 180.0, 10.0, 12.0]],
        [1, [-180.0, -178.0, 10.0, 12.0]],
    ]


@pytest.mark.parametrize(
    "func", ["calc_otsu_threshold", "calc_yen_threshold", "calc_isodata_threshold"]
)
def test_thresholds_ignore_nonfinite_and_flatten(func):
    """Otsu, Yen and ISODATA skip NaN/inf and give the same result for 2-D input."""
    import rsgispy.tools.thresholding as thr  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(3)
    data = np.concatenate([rng.normal(2.0, 0.5, 300), rng.normal(6.0, 0.5, 300)])
    thres_fn = getattr(thr, func)
    ref = thres_fn(data)
    assert 2.0 < ref < 6.0
    with_nan = np.concatenate([data, [np.nan, np.inf, -np.inf]])
    assert thres_fn(with_nan) == pytest.approx(ref)
    assert thres_fn(data.reshape(20, 30)) == pytest.approx(ref)
    with pytest.raises(rsgispy.RSGISPyException):
        thres_fn(np.array([np.nan, np.nan]))
    assert thr.get_nbins_histogram(data.reshape(20, 30)) == thr.get_nbins_histogram(data)


@pytest.mark.parametrize(
    "func", ["calc_otsu_threshold", "calc_yen_threshold", "calc_isodata_threshold"]
)
def test_thresholds_default_to_256_bins(func):
    """The histogram thresholds use 256 bins by default; ``bins='fd'`` keeps
    the Freedman-Diaconis rule, and a single outlier no longer explodes the
    number of bins."""
    import rsgispy.tools.thresholding as thr  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(3)
    data = np.concatenate([rng.normal(2.0, 0.5, 300), rng.normal(6.0, 0.5, 300)])
    thres_fn = getattr(thr, func)
    assert thres_fn(data) == pytest.approx(thres_fn(data, bins=256))
    assert 2.0 < thres_fn(data, bins="fd") < 6.0
    assert 2.0 < thres_fn(data, bins=64) < 6.0
    # One extreme outlier: FD would need ~10^7 bins; 256 bins stay cheap.
    with_outlier = np.concatenate([data, [1.0e8]])
    assert np.isfinite(thres_fn(with_outlier))
    for bad in (1, 0, -5, "auto", 2.5):
        with pytest.raises(rsgispy.RSGISPyException):
            thres_fn(data, bins=bad)


def test_hist_cross_entropy_takes_bins():
    """calc_hist_cross_entropy takes the same ``bins`` argument."""
    import rsgispy.tools.thresholding as thr  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(4)
    data = np.concatenate([rng.normal(2.0, 0.5, 300), rng.normal(6.0, 0.5, 300)])
    assert thr.calc_hist_cross_entropy(data, 4.0) == pytest.approx(
        thr.calc_hist_cross_entropy(data, 4.0, bins=256)
    )
    assert np.isfinite(thr.calc_hist_cross_entropy(data, 4.0, bins="fd"))


def test_date_helpers_reject_bad_input():
    """Non-positive intervals and dates before the base date raise."""
    import datetime  # pylint: disable=import-outside-toplevel

    import rsgispy.tools.dates as rdates  # pylint: disable=import-outside-toplevel

    start = datetime.datetime(2020, 1, 1)
    end = datetime.datetime(2020, 1, 4)
    assert len(rdates.get_datetime_increment_lst(start, end, datetime.timedelta(days=1))) == 3
    for bad in (datetime.timedelta(0), datetime.timedelta(days=-1)):
        with pytest.raises(ValueError):
            rdates.get_datetime_increment_lst(start, end, bad)

    base = datetime.date(2020, 3, 1)
    assert rdates.get_days_since(2020, 61, base) == 0
    assert rdates.get_days_since_date(2020, 3, 2, base) == 1
    for call in (
        lambda: rdates.get_days_since(2020, 10, base),  # same year, before
        lambda: rdates.get_days_since(2019, 100, base),  # earlier year
        lambda: rdates.get_days_since_date(2020, 2, 1, base),
        lambda: rdates.get_days_since_date(2019, 6, 1, base),
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            call()


def test_ftp_and_cmr_downloads_stay_in_out_dir(tmp_path, monkeypatch):
    """Remote names with '../' cannot write outside the output folder."""
    import rsgispy.dataaccess.nasa_cmr as cmr_mod  # pylint: disable=import-outside-toplevel
    import rsgispy.tools.ftp as ftp_mod  # pylint: disable=import-outside-toplevel

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    written = []

    def _fake_dl(**kwargs):
        written.append(kwargs.get("local_file") or kwargs.get("out_file_path"))
        return True

    def _run_queue(records):
        def _proc(_db, record_fn, use_pbar=True):
            for rec in records:
                try:
                    record_fn(rec)
                except rsgispy.RSGISPyException:
                    written.append("rejected")
        return _proc

    monkeypatch.setattr(ftp_mod, "download_ftp_file", _fake_dl)
    monkeypatch.setattr(ftp_mod, "process_download_queue_db", _run_queue([
        {"ftp_url": "h", "rmt_path": "/pub/../../evil.txt"},
        {"ftp_url": "h", "rmt_path": "/pub/data/ok.txt"},
    ]))
    ftp_mod.download_files_use_lst_db(
        db_file="queue.db", out_dir_path=str(out_dir), create_dir_struct=True
    )
    assert written == ["rejected", str(out_dir / "pub" / "data" / "ok.txt")]

    written.clear()
    monkeypatch.setattr(cmr_mod, "HAVE_REQUESTS", True)
    monkeypatch.setattr(cmr_mod.rsgispy.tools.credentials, "get_username_password",
                        lambda _f: ("u", "p"))
    monkeypatch.setattr(cmr_mod, "cmr_download_file_http", _fake_dl)
    monkeypatch.setattr(cmr_mod, "process_download_queue_db", _run_queue([
        {"producer_granule_id": "../../evil.h5", "granule_url": "https://x/a"},
    ]))
    cmr_mod.download_granules_use_dwnld_db(
        db_file="queue.db", out_path=str(out_dir), user_pass_file="creds.txt"
    )
    assert written == [str(out_dir / "evil.h5")]


def test_ftp_downloads_write_incomplete_then_rename(tmp_path, monkeypatch):
    """A failed FTP download leaves no partial file; pycurl handles are closed."""
    import rsgispy.tools.ftp as ftp_mod  # pylint: disable=import-outside-toplevel

    class _FakeFTP:
        fail = False

        def __init__(self, *args, **kwargs):
            pass

        def login(self, **kwargs):
            pass

        def retrbinary(self, cmd, callback):
            callback(b"partial")
            if _FakeFTP.fail:
                raise OSError("connection lost")

        def quit(self):
            pass

    monkeypatch.setattr(ftp_mod.ftplib, "FTP", _FakeFTP)
    out = tmp_path / "f.bin"
    _FakeFTP.fail = True
    assert not ftp_mod.download_ftp_file("h", "/f.bin", str(out), print_info=False)
    assert list(tmp_path.iterdir()) == []
    _FakeFTP.fail = False
    assert ftp_mod.download_ftp_file("h", "/f.bin", str(out), print_info=False)
    assert out.read_bytes() == b"partial"
    assert not (tmp_path / "f.bin.incomplete").exists()

    closed = []

    class _FakeCurl:
        TOTAL_TIME = SIZE_DOWNLOAD = 0

        def setopt(self, opt, val):
            if opt == "WRITEDATA":
                self.out_fp = val

        def perform(self):
            self.out_fp.write(b"x")
            if _FakeCurl.fail:
                raise fake_pycurl.error("boom")

        def getinfo(self, _key):
            return 0

        def close(self):
            closed.append(True)

    fake_pycurl = types.ModuleType("pycurl")
    fake_pycurl.error = type("error", (Exception,), {})
    fake_pycurl.Curl = _FakeCurl
    for name in ("URL", "FOLLOWLOCATION", "NOPROGRESS", "MAXREDIRS", "CONNECTTIMEOUT",
                 "TIMEOUT", "FTP_RESPONSE_TIMEOUT", "NOSIGNAL", "WRITEDATA",
                 "HTTPAUTH", "HTTPAUTH_ANY", "USERPWD"):
        setattr(fake_pycurl, name, name)
    monkeypatch.setitem(sys.modules, "pycurl", fake_pycurl)
    out2 = tmp_path / "g.bin"
    _FakeCurl.fail = True
    assert not ftp_mod.download_curl_ftp_file("ftp://h", "/g.bin", str(out2), print_info=False)
    assert not out2.exists() and not (tmp_path / "g.bin.incomplete").exists()
    _FakeCurl.fail = False
    assert ftp_mod.download_curl_ftp_file("ftp://h", "/g.bin", str(out2), print_info=False)
    assert out2.read_bytes() == b"x"
    assert closed == [True, True]


def test_tile_for_point_clamps_latitude():
    """Latitudes beyond +/-85.0511 map to the edge tiles instead of failing."""
    import rsgispy.tools.tilecache as tc  # pylint: disable=import-outside-toplevel

    for tms in (True, False):
        n_max = 2**5 - 1
        top = tc.get_tile_for_point(10.0, 90.0, 5, tms=tms)
        bottom = tc.get_tile_for_point(10.0, -90.0, 5, tms=tms)
        assert top == tc.get_tile_for_point(10.0, 85.0511, 5, tms=tms)
        assert bottom == tc.get_tile_for_point(10.0, -85.0511, 5, tms=tms)
        assert {top[1], bottom[1]} == {0, n_max}
    # The shared formula gives the same tiles as before for normal latitudes.
    mx, my = tc.get_web_mercator_xy(-4.08, 52.41)
    assert (mx, my) == pytest.approx((-454183.52243655623, 6874600.935967932))
    assert tc.get_tile_for_point(-4.08, 52.41, 12, tms=False)[:2] == (2001, 1345)
    # pylint: disable=protected-access
    assert tc._lonlat_to_frac_xyz(-4.08, 52.41, 12) == pytest.approx(
        (2001.5786666666665, 1345.3586098628425), abs=1e-9
    )


def test_http_json_rejects_5xx_and_wget_security_options(tmp_path, monkeypatch):
    """Verify HTTP >= 400 rejection and wget SSL/config-file handling."""

    class _Resp500:
        status_code = 500
        text = "Internal Server Error"

        def close(self):
            pass

    monkeypatch.setattr(http, "HAVE_REQUESTS", True)
    monkeypatch.setattr(
        http,
        "requests",
        types.SimpleNamespace(post=lambda *args, **kwargs: _Resp500()),
        raising=False,
    )
    with pytest.raises(rsgispy.RSGISPyException, match="500"):
        http.send_http_json_request("https://example.com/api", {"a": 1})

    recorded_cmds = []
    recorded_cfg = {}

    def _fake_call(cmd):
        recorded_cmds.append(list(cmd))
        for arg in cmd:
            if arg.startswith("--config="):
                cfg_path = arg.split("=", 1)[1]
                recorded_cfg["path"] = cfg_path
                recorded_cfg["mode"] = stat.S_IMODE(os.stat(cfg_path).st_mode)
                with open(cfg_path, "r", encoding="utf-8") as fp:
                    recorded_cfg["content"] = fp.read()
        return 0

    monkeypatch.setattr(http.subprocess, "call", _fake_call)

    out_path = str(tmp_path / "file.bin")
    ok, _ = http.wget_download_file(
        "https://example.com/file.bin",
        out_path,
        username="alice",
        password="secret",
    )
    assert ok is True
    assert "--no-check-certificate" not in recorded_cmds[0]
    assert all("--password" not in arg for arg in recorded_cmds[0])
    assert any(arg.startswith("--config=") for arg in recorded_cmds[0])
    assert "user = alice\npassword = secret\n" == recorded_cfg["content"]
    if os.name != "nt":
        assert recorded_cfg["mode"] == 0o600
    assert not os.path.exists(recorded_cfg["path"])

    ok2, _ = http.wget_download_file(
        "https://example.com/file.bin", out_path, verify_ssl=False
    )
    assert ok2 is True
    assert "--no-check-certificate" in recorded_cmds[1]

    with pytest.raises(rsgispy.RSGISPyException, match="newline"):
        http.wget_download_file(
            "https://example.com/file.bin",
            out_path,
            username="alice\nbad",
            password="secret",
        )


def test_ftp_list_parser_spaces_and_special_entries():
    """Preserve spaces in FTP LIST filenames and ignore total/. /.. entries."""
    # pylint: disable=protected-access
    assert ftp._parse_ftp_list_line("") is None
    assert ftp._parse_ftp_list_line("total 42") is None
    assert ftp._parse_ftp_list_line(
        "-rw-r--r-- 1 user group 1024 Jun 01 12:00 my raster file.tif"
    ) == (False, "my raster file.tif")
    assert ftp._parse_ftp_list_line(
        "drwxr-xr-x 2 user group 4096 Jun 01 12:00 sub folder"
    ) == (True, "sub folder")

    class _FakeFTP:
        def __init__(self):
            self.cwd_path = "/root"

        def cwd(self, path):
            self.cwd_path = path

        def retrlines(self, _cmd, callback):
            if self.cwd_path == "/root":
                lines = (
                    "total 16",
                    "drwxr-xr-x 2 u g 4096 Jun 01 12:00 .",
                    "drwxr-xr-x 2 u g 4096 Jun 01 12:00 ..",
                    "drwxr-xr-x 2 u g 4096 Jun 01 12:00 data dir",
                    "-rw-r--r-- 1 u g 100 Jun 01 12:00 scene 01.tif",
                )
            else:
                lines = ("-rw-r--r-- 1 u g 200 Jun 01 12:00 nested file.tif",)
            for ln in lines:
                callback(ln)

    ftp_files = {}
    non_dirs = ftp._traverse_nlst_ftp_dirs(
        _FakeFTP(), "/root", ftp_files, try_n_times=1
    )
    assert "/root/data dir" in ftp_files
    assert ftp_files["/root"] == ["/root/scene 01.tif"]
    assert ftp_files["/root/data dir"] == ["/root/data dir/nested file.tif"]
    assert sorted(non_dirs) == [
        "/root/data dir/nested file.tif",
        "/root/scene 01.tif",
    ]


def test_tilecache_tile_size_and_get_tiles():
    """Verify tile_size support and get_tiles boundary/TMS indexing."""
    res_256 = tilecache.resolution(10, tile_size=256)
    res_512 = tilecache.resolution(10, tile_size=512)
    assert np.isclose(res_512, res_256 / 2.0)

    t256 = tilecache.get_tile_for_point(-4.08, 52.41, zoom=10, tile_size=256)
    t512 = tilecache.get_tile_for_point(-4.08, 52.41, zoom=10, tile_size=512)
    assert t256 == t512

    # Exact quadrant at zoom=1: west=[-180,0], north=[0,85] -> XYZ (0,0,1), TMS (0,1,1)
    xyz_tiles = tilecache.get_tiles([-180.0, 0.0, 0.0, 85.0], zooms=1, tms=False)
    tms_tiles = tilecache.get_tiles([-180.0, 0.0, 0.0, 85.0], zooms=1, tms=True)
    assert xyz_tiles[1] == [(0, 0, 1)]
    assert tms_tiles[1] == [(0, 1, 1)]


def test_wmts_optional_deps_timeout_and_mixed_tile_modes(tmp_path, monkeypatch):
    """Verify optional dependency guards, timeout forwarding, and mode normalisation."""
    with patch.dict(sys.modules, {"owslib": None, "owslib.wmts": None}):
        with pytest.raises(rsgispy.RSGISPyException, match="owslib"):
            wmts.get_wmts_layer_list("https://example.com/wmts")

    monkeypatch.setattr(wmts, "HAVE_PIL", False)
    with pytest.raises(rsgispy.RSGISPyException, match="pillow"):
        wmts.get_wmts_as_img(
            "https://example.com/wmts",
            "layer",
            [0.0, 1000.0, 0.0, 1000.0],
            3857,
            str(tmp_path / "out.tif"),
        )
    monkeypatch.setattr(wmts, "HAVE_PIL", True)

    captured_timeout = {}
    tile_modes = ["RGB", "RGBA", "L", "P"]

    class _FakeTileMatrix:
        def __init__(self):
            self.identifier = "1"
            self.scaledenominator = 279541132.0143589
            self.topleftcorner = (-20037508.34, 20037508.34)
            self.tilewidth = 256
            self.tileheight = 256
            self.matrixwidth = 2
            self.matrixheight = 2

    class _FakeTMS:
        def __init__(self):
            self.crs = "EPSG:3857"
            self.tilematrix = {"1": _FakeTileMatrix()}

    class _FakeLayer:
        def __init__(self):
            self.tilematrixsets = ["GoogleMapsCompatible"]
            self.styles = {"default": {}}

    class _FakeWMTSWithTimeout:
        def __init__(self, url, timeout=None):
            captured_timeout["url"] = url
            captured_timeout["timeout"] = timeout
            self.contents = {"lyr": _FakeLayer()}
            self.tilematrixsets = {"GoogleMapsCompatible": _FakeTMS()}
            self._call_idx = 0

        def gettile(self, **_kwargs):
            mode = tile_modes[self._call_idx % len(tile_modes)]
            self._call_idx += 1
            if mode == "P":
                pil_img = Image.new("RGB", (256, 256), color=(10, 20, 30)).convert("P")
            elif mode == "L":
                pil_img = Image.new("L", (256, 256), color=128)
            elif mode == "RGBA":
                pil_img = Image.new("RGBA", (256, 256), color=(10, 20, 30, 255))
            else:
                pil_img = Image.new("RGB", (256, 256), color=(10, 20, 30))
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            return buf

    fake_owslib_wmts = types.ModuleType("owslib.wmts")
    fake_owslib_wmts.WebMapTileService = _FakeWMTSWithTimeout
    fake_owslib = types.ModuleType("owslib")
    fake_owslib.wmts = fake_owslib_wmts

    with patch.dict(
        sys.modules, {"owslib": fake_owslib, "owslib.wmts": fake_owslib_wmts}
    ):
        layers = wmts.get_wmts_layer_list("https://example.com/wmts", timeout=12.5)
        assert layers == ["lyr"]
        assert captured_timeout["timeout"] == 12.5

        out_tif = str(tmp_path / "mixed_modes.tif")
        wmts.get_wmts_as_img(
            "https://example.com/wmts",
            "lyr",
            [-5000000.0, 5000000.0, -5000000.0, 5000000.0],
            3857,
            out_tif,
            zoom_level="1",
            tmp_dir=str(tmp_path / "wmts_tmp"),
            timeout=15.0,
        )
        assert captured_timeout["timeout"] == 15.0

    with rasterio.open(out_tif) as ds:
        assert ds.count == 3
        assert ds.width > 0 and ds.height > 0


def test_imaging_optional_pil_guard(tmp_path, monkeypatch):
    """Verify PIL guards in imaging.py raise RSGISPyException with pillow/imaging."""
    monkeypatch.setattr(imaging, "HAVE_PIL", False)
    with pytest.raises(rsgispy.RSGISPyException, match="pillow"):
        imaging.list_exif_info_pil(str(tmp_path / "x.jpg"))
    monkeypatch.setattr(imaging, "HAVE_IMAGEIO", True)
    with pytest.raises(rsgispy.RSGISPyException, match="pillow"):
        imaging.animate_img_set(
            [str(tmp_path / "x.png")],
            str(tmp_path / "out.gif"),
            resize=True,
        )


def test_download_queue_db_sqlite(tmp_path):
    """The SQLite download queue round-trips records and resumes pending ones."""
    from rsgispy.tools import _download_common as dlc  # pylint: disable=import-outside-toplevel

    db_file = str(tmp_path / "queue.db")
    dlc.write_download_queue_db(db_file, [])
    assert dlc.read_download_queue_db(db_file) == []

    dlc.write_download_queue_db(
        db_file,
        [
            {"file_name": "a.txt", "lcl_path": "", "downloaded": False},
            {"file_name": "b.txt", "lcl_path": "", "downloaded": False},
            {"file_name": "c.txt", "lcl_path": "/x/c.txt", "downloaded": True},
        ],
    )
    records = dlc.read_download_queue_db(db_file)
    assert [r["file_name"] for r in records] == ["a.txt", "b.txt", "c.txt"]
    assert [r["id"] for r in records] == [1, 2, 3]
    assert len(dlc.read_download_queue_db(db_file, pending_only=True)) == 2

    def _dl(rcd):
        return rcd["file_name"] == "a.txt", f"/out/{rcd['file_name']}"

    dlc.process_download_queue_db(db_file, _dl, use_pbar=False)
    pending = dlc.read_download_queue_db(db_file, pending_only=True)
    assert [r["file_name"] for r in pending] == ["b.txt"]
    done = {r["file_name"]: r for r in dlc.read_download_queue_db(db_file)}
    assert done["a.txt"]["downloaded"] is True
    assert done["a.txt"]["lcl_path"] == "/out/a.txt"

    with pytest.raises(rsgispy.RSGISPyException, match="does not exist"):
        dlc.read_download_queue_db(str(tmp_path / "missing.db"))

    legacy = tmp_path / "legacy.json"
    legacy.write_text('{"data": []}')
    with pytest.raises(rsgispy.RSGISPyException, match="not a SQLite database"):
        dlc.read_download_queue_db(str(legacy))


@pytest.mark.skipif(
    __import__("rsgispy.tools._exiftool", fromlist=["x"]).find_exiftool() is None,
    reason="ExifTool program not installed",
)
def test_exiftool_helper_real(tmp_path):
    """Round-trip tags through the real ExifTool with the internal helper."""
    from PIL import Image  # pylint: disable=import-outside-toplevel

    from rsgispy.tools._exiftool import ExifToolHelper  # pylint: disable=import-outside-toplevel

    img = tmp_path / "photo é.jpg"
    Image.new("RGB", (8, 8)).save(img)
    with ExifToolHelper() as et:
        out = et.set_tags(
            img,
            {
                "EXIF:GPSLatitude": 52.4,
                "EXIF:GPSLatitudeRef": "N",
                "XMP:RelativeAltitude": 80.0,
                # Not writable: ExifTool warns but still updates the file.
                "Composite:GPSAltitude": 3.0,
            },
            params=["-P", "-overwrite_original"],
        )
        assert "1 image files updated" in out
        meta = et.get_metadata([img, img])
        assert len(meta) == 2
        assert meta[0]["EXIF:GPSLatitude"] == pytest.approx(52.4)
        assert meta[0]["EXIF:GPSLatitudeRef"] == "N"
        assert meta[0]["XMP:RelativeAltitude"] == pytest.approx(80.0)
        with pytest.raises(rsgispy.RSGISPyException, match="File not found"):
            et.get_metadata(tmp_path / "missing.jpg")
        # The process keeps working after an error.
        assert len(et.get_metadata(img)) == 1
    assert imaging.get_exif_info(str(img))["EXIF:GPSLatitude"] == pytest.approx(52.4)
