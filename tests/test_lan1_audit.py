"""Data-lan1 audit must preserve original files and handle export roundoff and long paths."""
from pathlib import Path

from PIL import Image
import pytest
import yaml

from scripts.data.audit_lan1 import audit, digest, io_path, parse_obb


def test_export_roundoff_is_clipped_only_in_memory() -> None:
    text = '0 0 0 1.0000000000000002 0 1.0000000000000002 1 -1e-16 1'
    result = parse_obb(text,{0:'printer'})
    assert result == [[0.,0.,0.,1.,0.,1.,1.,0.,1.]]
    assert '1.0000000000000002' in text


@pytest.mark.parametrize('text',[
    '0 0 0 1.01 0 1 1 0 1', '0 0 0 1 0 1 nan 0 1',
    '2 0 0 1 0 1 1 0 1', '0 0 0 0 0 0 0 0 0', '0 .5 .5 .2 .2',
])
def test_invalid_obb_is_not_silently_accepted(text: str) -> None:
    with pytest.raises(ValueError):parse_obb(text,{0:'printer'})


def test_read_only_audit_tracks_duplicates_and_does_not_rewrite_exports(tmp_path: Path) -> None:
    root = tmp_path/'data_lan1';dataset=root/'printer/export'
    dataset.mkdir(parents=True)
    config=dataset/'data.yaml'
    config.write_text(yaml.safe_dump({'train':'train/images','val':'valid/images','test':'test/images','names':{0:'printer'}}))
    labels=[]
    for split in ['train','valid']:
        image=dataset/split/'images/sample_jpg.rf.abc.jpg';image.parent.mkdir(parents=True)
        Image.new('RGB',(64,64),'white').save(image)
        label=dataset/split/'labels'/image.with_suffix('.txt').name;label.parent.mkdir()
        label.write_text('0 0 0 1.0000000000000002 0 1 1 0 1\n');labels.append(label)
    before={str(p):digest(p) for p in [config,*labels]}
    result=audit(root,tmp_path/'report')
    assert result['summary']['images']==2
    assert result['summary']['exact_duplicate_groups']==1
    assert result['summary']['roboflow_group_split_conflicts']==1
    assert not result['issues']
    assert before=={str(p):digest(p) for p in [config,*labels]}


def test_long_file_access_does_not_require_renaming_user_files(tmp_path: Path) -> None:
    path=tmp_path/('folder_'+'x'*70)/('folder_'+'y'*70)/('image_'+'z'*100+'.txt')
    io_path(path.parent).mkdir(parents=True)
    io_path(path).write_text('unchanged source',encoding='utf-8')
    assert io_path(path).read_text(encoding='utf-8')=='unchanged source'
    assert len(digest(path))==64
