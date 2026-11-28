/** Real photographs for the crop atlas. Credits apply to the images, independently of the code licence.
 * Sources and image hashes: docs/crop-photo-sources.json. No generative image edits.
 */
export type PhotoCredit = {
  author: string
  license: string
  licenseUrl: string
  sourceUrl: string
  title: string
}
export type CropPhoto = {
  plant: string
  detail: string
  collage: string
  plantCredit: PhotoCredit
  detailCredit: PhotoCredit
}
export const cropPhotos: Record<string, CropPhoto> = {
  wheat: {
    plant: 'crop-photos/wheat-plant.jpg',
    detail: 'crop-photos/wheat-detail.jpg',
    collage: 'crop-photos/wheat-atlas.jpg',
    plantCredit: {
      author: 'Chaos Tyrone',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/field-of-wheat-23391538/',
      title: 'field-of-wheat',
    },
    detailCredit: {
      author: 'Evgeniya Kuzmina',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/ripe-wheat-field-10924605/',
      title: 'ripe-wheat-field',
    },
  },
  maize: {
    plant: 'crop-photos/maize-plant.jpg',
    detail: 'crop-photos/maize-detail.jpg',
    collage: 'crop-photos/maize-atlas.jpg',
    plantCredit: {
      author: '#D67 HUNTER',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/lush-green-corn-field-in-summer-light-35067651/',
      title: 'lush-green-corn-field-in-summer-light',
    },
    detailCredit: {
      author: 'mali maeder',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/yellow-corn-547263/',
      title: 'yellow-corn',
    },
  },
  peanut: {
    plant: 'crop-photos/peanut-plant.jpg',
    detail: 'crop-photos/peanut-detail.jpg',
    collage: 'crop-photos/peanut-atlas.jpg',
    plantCredit: {
      author: 'Aishwarya Manvikar · A. Padmanabha Reddy',
      license: 'CC BY 4.0',
      licenseUrl: 'https://creativecommons.org/licenses/by/4.0/',
      sourceUrl: 'https://data.mendeley.com/datasets/22p2vcbxfk/3',
      title: 'Healthy leaf IMG_0308.JPG',
    },
    detailCredit: {
      author: 'shattha pilabut',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/close-up-photo-of-peanuts-135755/',
      title: 'close-up-photo-of-peanuts',
    },
  },
  cucumber: {
    plant: 'crop-photos/cucumber-plant.jpg',
    detail: 'crop-photos/cucumber-detail.jpg',
    collage: 'crop-photos/cucumber-atlas.jpg',
    plantCredit: {
      author: 'Mariya Muschard',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl:
        'https://www.pexels.com/photo/close-up-photo-of-a-green-cucumber-on-a-stem-9020085/',
      title: 'close-up-photo-of-a-green-cucumber-on-a-stem',
    },
    detailCredit: {
      author: 'Lo',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/cucumber-2329440/',
      title: 'cucumber',
    },
  },
  tomato: {
    plant: 'crop-photos/tomato-plant.jpg',
    detail: 'crop-photos/tomato-detail.jpg',
    collage: 'crop-photos/tomato-atlas.jpg',
    plantCredit: {
      author: 'bacho nadiradze',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl:
        'https://www.pexels.com/photo/potted-green-tomato-plant-growing-in-room-on-windowsill-7208483/',
      title: 'potted-green-tomato-plant-growing-in-room-on-windowsill',
    },
    detailCredit: {
      author: 'Eric Nixon',
      license: 'Pexels License',
      licenseUrl: 'https://www.pexels.com/license/',
      sourceUrl: 'https://www.pexels.com/photo/close-up-shot-of-a-tomatoes-9889794/',
      title: 'close-up-shot-of-a-tomatoes',
    },
  },
}
export function getCropPhoto(crop: string): CropPhoto | undefined {
  return cropPhotos[crop]
}
