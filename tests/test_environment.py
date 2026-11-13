from cv_project.smoke import check_environment


def test_image_to_model_forward_pass():
    result = check_environment()
    assert result["output_shape"] == [1, 1000]
